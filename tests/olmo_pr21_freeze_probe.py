"""AR-path and freeze-policy probe for the PR #21 OLMo arm, run as a subprocess.

    python -I -B tests/olmo_pr21_freeze_probe.py --repo <checkout> --out <dir> \
        --overrides-json '<JSON list of Hydra overrides>' [--report-module <module>] \
        [--missing-checkpoint]
    python -I -B tests/olmo_pr21_freeze_probe.py --repo <checkout> --out <dir> \
        --loader-calls '<JSON object: case name -> list of Hydra overrides>' [--real-loader] \
        [--local-dirs '<JSON object: case name -> list of load paths>' \
         [--group-rank <0 or 1> --group-init <init method URL>]]

The probe builds the PR #21 model from ``<checkout>`` with that checkout's own
Hydra config, ``build_model_config``, ``build_training_config``,
``UnifiedTransformer`` and ``ZoneATrainer``. Three things are replaced, because
the real assets are unavailable offline: the OLMo checkpoint becomes a tiny
seeded OLMo-architecture model returned by a recording fake loader, and the
time-series and DNA encoders become small frozen stubs. The repository
tokenizer is the real one, loaded from local files only. The model is built
with ``<checkout>`` as the working directory, as a launch does, so the preset's
repo-relative tokenizer path resolves unchanged.

It records a text-only forward with a direct backbone reference, a bounded
greedy generation with a naive reference loop, the optimizer groups, and one
optimizer step over two micro-batches (two ALM describe samples, then a text
ChatML sample), and writes ``probe.json`` and ``tensors.pt`` into ``<dir>``.
The trainer's first scheduled step has a learning rate of 0 (linear warmup), so
the probe steps at each group's configured initial rate to make the update
visible.

With ``--missing-checkpoint`` the fake loader raises ``OSError`` as an empty
local cache does, and the probe records how model construction fails.

With ``--loader-calls`` the probe composes each case and constructs
``UnifiedTransformer`` on each of its three backbone load paths: one process,
and local ranks 0 and 1 of an initialized process group (``torch.distributed``
is faked and its barriers are counted). It records every backbone
``from_pretrained`` call, with its arguments and the number of barriers passed
before it, and how construction failed, and writes ``probe.json``. Each
recorded call raises ``OSError``, so nothing is loaded. With ``--real-loader``
the call first runs the real ``from_pretrained`` from the local cache and
records the input-embedding table it returned, or the error it raised. The
faked group is two gloo ranks, and an all-reduce sums what this rank sent over
both, as if the other rank had sent the same.

With ``--local-dirs`` each load path of a case runs in its own scratch working
directory instead, and the paths the case lists find a directory named after
the backbone ID there. The two rank paths then form one simulated group: a first
pass stops each rank at its first all-reduce and keeps what it sent, and a
second pass gives every rank's all-reduce the sum of both. Each path also
records its all-reduces and the error message. With ``--group-rank`` and
``--group-init`` the process instead joins a real two-rank gloo group as that
rank, and builds only that rank's path, with real barriers and all-reduces.

It does not import ``src.benchmark`` unless ``--report-module`` names it, so it
also runs against another checkout, such as the OLMo baseline worktree. Run it
with the working directory set to a scratch directory: the trainer module
creates ``log/`` in the working directory at import.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

PINNED_BACKBONE_ID = "allenai/OLMo-1B-0724-hf"
TINY_OLMO = {
    "vocab_size": 50304,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "max_position_embeddings": 256,
}
EOS_TOKEN_ID = 50279
PAD_TOKEN_ID = 1
ENCODER_STUB_WIDTH = 8
WEIGHT_SEED = 1234
DRAW_SEED = 4321
GENERATE_TOKENS = 4
ABSENT = "<absent>"
# Backbone load paths of UnifiedTransformer: name -> local rank (None: one process).
LOAD_PATHS = {"single": None, "rank0": "0", "rank1": "1"}
RANK_ENV = ("PALS_LOCAL_RANKID", "LOCAL_RANK")
# The rank paths are the two ranks of one gloo group.
GROUP_BACKEND = "gloo"
GROUP_SIZE = 2
GROUP_TIMEOUT_SECONDS = 30

TEXT_CONVERSATION = (
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Name a noble gas."},
    {"role": "assistant", "content": "Argon is a noble gas."},
)
DESCRIBE_RECORDS = (
    ("A layered oxide with octahedral cobalt sites.", 3),
    ("A cubic perovskite with corner-sharing titanium octahedra.", 5),
)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--overrides-json", default=None)
    parser.add_argument("--loader-calls", default=None)
    parser.add_argument("--real-loader", action="store_true")
    parser.add_argument("--local-dirs", default=None)
    parser.add_argument("--group-rank", default=None, type=int, choices=range(GROUP_SIZE))
    parser.add_argument("--group-init", default=None)
    parser.add_argument("--report-module", default=None)
    parser.add_argument("--missing-checkpoint", action="store_true")
    args = parser.parse_args(argv)
    if (args.overrides_json is None) == (args.loader_calls is None):
        parser.error("give exactly one of --overrides-json and --loader-calls")
    if args.loader_calls is not None and (args.report_module or args.missing_checkpoint):
        parser.error("--loader-calls takes neither --report-module nor --missing-checkpoint")
    if args.real_loader and args.loader_calls is None:
        parser.error("--real-loader needs --loader-calls")
    if args.local_dirs is not None and args.loader_calls is None:
        parser.error("--local-dirs needs --loader-calls")
    if (args.group_rank is None) != (args.group_init is None):
        parser.error("give both or neither of --group-rank and --group-init")
    if args.group_rank is not None and args.local_dirs is None:
        parser.error("--group-rank needs --local-dirs")
    return args


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


@contextlib.contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def build_tiny_olmo(attn_implementation: str):
    """Build a seeded tiny OLMo model; the global RNG is left untouched."""
    import torch
    from transformers import OlmoConfig, OlmoForCausalLM

    config = OlmoConfig(
        **TINY_OLMO,
        tie_word_embeddings=False,
        pad_token_id=PAD_TOKEN_ID,
        bos_token_id=None,
        eos_token_id=EOS_TOKEN_ID,
        attn_implementation=attn_implementation,
    )
    with torch.random.fork_rng(devices=[]):
        model = OlmoForCausalLM(config)
    generator = torch.Generator().manual_seed(WEIGHT_SEED)
    with torch.no_grad():
        for _, param in model.named_parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.02)
    return model


def _recording_backbone_loader(calls: list[dict[str, Any]], *, missing: bool):
    def from_pretrained(*args: Any, **kwargs: Any):
        calls.append({"args": _jsonable(list(args)), "kwargs": _jsonable(kwargs)})
        if missing:
            raise OSError(f"{args[0] if args else None!r} is not in the local cache")
        if len(calls) != 1:
            raise AssertionError("the backbone was loaded more than once")
        if list(args) != [PINNED_BACKBONE_ID] or kwargs.get("local_files_only") is not True:
            raise AssertionError(f"unexpected backbone load: args={args!r} kwargs={kwargs!r}")
        return build_tiny_olmo(str(kwargs.get("attn_implementation")))

    return from_pretrained


def _recording_tokenizer_loader(calls: list[dict[str, Any]], original: Any):
    def from_pretrained(*args: Any, **kwargs: Any):
        calls.append({"args": _jsonable(list(args)), "kwargs": _jsonable(kwargs)})
        if kwargs.get("local_files_only") is not True:
            raise AssertionError(f"tokenizer load without local_files_only: {kwargs!r}")
        return original(*args, **kwargs)

    return from_pretrained


def _encoder_stub(modality: str):
    import torch

    class EncoderStub(torch.nn.Module):
        """Frozen stand-in for an encoder whose weights are not offline; never called."""

        hidden_dim = ENCODER_STUB_WIDTH

        def __init__(self, **_kwargs: Any) -> None:
            super().__init__()
            self.weights = torch.nn.Linear(ENCODER_STUB_WIDTH, ENCODER_STUB_WIDTH)

        def forward(self, *_args: Any, **_kwargs: Any):
            raise AssertionError(f"the probe batches carry no {modality} input")

    EncoderStub.__name__ = f"{modality.title().replace('_', '')}EncoderStub"
    return EncoderStub


def naive_greedy(backbone, prompt, steps: int, eos_token_id: int):
    """Greedy decoding without a KV cache: re-run the full prefix each step."""
    import torch

    ids = prompt.unsqueeze(0)
    tokens: list[int] = []
    margins: list[float] = []
    for _ in range(steps):
        logits = backbone(input_ids=ids, use_cache=False).logits[0, -1].double()
        top = torch.topk(logits, 2)
        margins.append(float(top.values[0] - top.values[1]))
        token = int(top.indices[0])
        tokens.append(token)
        ids = torch.cat([ids, torch.tensor([[token]], dtype=ids.dtype)], dim=1)
        if token == eos_token_id:
            break
    return tokens, margins


def _unique_ids(batch: dict[str, Any]) -> list[int]:
    text = batch["text"]
    return sorted({int(token) for token in text.flatten().tolist() if int(token) != PAD_TOKEN_ID})


def _model_config_record(model_config: Any) -> dict[str, Any]:
    return {
        "backend": getattr(model_config, "backend", ABSENT),
        "backend_contract_version": getattr(model_config, "backend_contract_version", ABSENT),
        "llm_backbone_id": model_config.llm_backbone_id,
        "trainable_token_ids": _jsonable(model_config.trainable_token_ids),
        "attn_implementation": model_config.attn_implementation,
        "freeze_backbone": model_config.freeze_backbone,
        "freeze_encoders": model_config.freeze_encoders,
        "is_interleaved_qa": model_config.is_interleaved_qa,
    }


def _check_origins(modules: tuple[Any, ...], repo: Path) -> None:
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(repo):
            raise SystemExit(f"{module.__name__} was not imported from the target checkout")


class _Sent(BaseException):
    """Stops a first group pass at a rank's first all-reduce, keeping what it sent.

    A ``BaseException``, so the model's ``except Exception`` blocks let it through.
    """

    def __init__(self, sent: list[Any]) -> None:
        super().__init__(sent)
        self.sent = sent


def _send_and_stop(sent: list[Any]) -> list[Any]:
    raise _Sent(sent)


def _no_other_rank(sent: list[Any]) -> list[Any]:
    # In a real group this all-reduce would wait for a rank that never sends.
    raise RuntimeError("the other rank of the group never reached this all-reduce")


def _same_on_every_rank(sent: list[Any]) -> list[Any]:
    return [value * GROUP_SIZE for value in sent]


def _record_backbone_loads(
    model_module: Any,
    model_config: Any,
    repo: Path,
    *,
    local_rank: str | None,
    real: bool,
    cwd: Path | None = None,
    reduce: Any = _same_on_every_rank,
    detail: bool = False,
) -> dict[str, Any]:
    """Construct the model on one load path; record each backbone load and the failure.

    On a rank path, unless a real process group is initialized, the group is
    faked: ``reduce`` maps what this rank sends to an all-reduce to what it
    gets back. In a real group the barriers and all-reduces run for real. The
    model is built in ``cwd`` (default: the checkout). ``detail`` adds each
    all-reduce and the error message to the record.
    """
    from unittest import mock

    import torch
    import transformers

    dist = torch.distributed
    real_group = dist.is_available() and dist.is_initialized()
    original = transformers.AutoModelForCausalLM.from_pretrained
    original_barrier, original_all_reduce = dist.barrier, dist.all_reduce
    calls: list[dict[str, Any]] = []
    barriers = [0]
    collectives: list[dict[str, Any]] = []

    def from_pretrained(*args: Any, **kwargs: Any):
        call = {
            "args": _jsonable(list(args)),
            "kwargs": _jsonable(kwargs),
            "barriers_before": barriers[0],
        }
        calls.append(call)
        if not real:
            raise OSError("the probe records this backbone load and loads nothing")
        try:
            backbone = original(*args, **kwargs)
        except Exception as exc:
            call["load_error"] = type(exc).__name__
            raise
        table = backbone.get_input_embeddings().weight
        call["loaded"] = {
            "shape": list(table.shape),
            "dtype": str(table.dtype),
            "row0": [float(value) for value in table[0, :4].float().tolist()],
            "config_vocab_size": backbone.config.vocab_size,
            "generation_eos_token_id": _jsonable(backbone.generation_config.eos_token_id),
        }
        raise OSError("the probe stops after the backbone load")

    def barrier(*args: Any, **kwargs: Any) -> None:
        barriers[0] += 1
        if real_group:
            original_barrier(*args, **kwargs)

    def all_reduce(tensor: Any, *args: Any, **kwargs: Any) -> None:
        op = kwargs.get("op", args[0] if args else dist.ReduceOp.SUM)
        sent = tensor.tolist()
        collective = {
            "op": "SUM" if op == dist.ReduceOp.SUM else repr(op),
            "options": sorted(kwargs),
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "device": str(tensor.device),
            "sent": sent,
            "barriers_before": barriers[0],
            "loads_before": len(calls),
        }
        collectives.append(collective)
        if real_group:
            original_all_reduce(tensor, *args, **kwargs)
        elif op != dist.ReduceOp.SUM:
            raise AssertionError(f"the probe fakes a SUM all-reduce only, not {op!r}")
        else:
            tensor.copy_(torch.tensor(reduce(sent), dtype=tensor.dtype))
        collective["received"] = tensor.tolist()

    environ = {key: value for key, value in os.environ.items() if key not in RANK_ENV}
    if local_rank is not None:
        environ["LOCAL_RANK"] = local_rank
    patches = [
        mock.patch.dict(os.environ, environ, clear=True),
        mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained", from_pretrained),
        mock.patch.object(model_module, "TimeSeriesEncoder", _encoder_stub("time_series")),
        mock.patch.object(model_module, "DNAEncoder", _encoder_stub("dna")),
    ]
    if local_rank is not None and not real_group:
        patches += [
            mock.patch.object(dist, "is_initialized", lambda: True),
            mock.patch.object(dist, "get_backend", lambda *_args, **_kwargs: GROUP_BACKEND),
            mock.patch.object(dist, "get_world_size", lambda *_args, **_kwargs: GROUP_SIZE),
        ]
    if local_rank is not None:
        patches += [
            mock.patch.object(dist, "barrier", barrier),
            mock.patch.object(dist, "all_reduce", all_reduce),
        ]
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        stack.enter_context(_working_directory(repo if cwd is None else cwd))
        try:
            model_module.UnifiedTransformer(model_config)
        except Exception as exc:
            error = type(exc).__name__
            cause = type(exc.__cause__).__name__ if exc.__cause__ else None
            message = str(exc)
        else:
            error = cause = message = None
    record = {"calls": calls, "barriers": barriers[0], "error": error, "cause": cause}
    if detail:
        record.update(message=message, collectives=collectives)
    return record


def _group_loads(
    model_module: Any,
    model_config: Any,
    repo: Path,
    workdir: Path,
    local_dir_on: list[str],
    *,
    real: bool,
    group_rank: int | None,
) -> dict[str, Any]:
    """Build the model on each load path of one case, each in its own working directory.

    The paths in ``local_dir_on`` find a directory named after the backbone ID
    in theirs. In a real group only this process's rank path runs. Otherwise the
    rank paths form one simulated group: a first pass stops each rank at its first
    all-reduce and keeps what it sent; a second pass gives every rank's all-reduce
    the sum of both, or fails it if a rank never sent.
    """
    unknown = sorted(set(local_dir_on) - set(LOAD_PATHS))
    if unknown:
        raise SystemExit(f"--local-dirs names unknown load paths: {unknown}")
    cwds = {}
    for path in LOAD_PATHS:
        cwds[path] = workdir / path
        cwds[path].mkdir(parents=True)
        if path in local_dir_on:
            (cwds[path] / str(model_config.llm_backbone_id)).mkdir(parents=True)

    def run(path: str, reduce: Any = _no_other_rank) -> dict[str, Any]:
        return _record_backbone_loads(
            model_module,
            model_config,
            repo,
            local_rank=LOAD_PATHS[path],
            real=real,
            cwd=cwds[path],
            reduce=reduce,
            detail=True,
        )

    if group_rank is not None:
        path = f"rank{group_rank}"
        return {path: run(path)}
    sent = {}
    for path, local_rank in LOAD_PATHS.items():
        if local_rank is None:
            continue
        try:
            run(path, _send_and_stop)
        except _Sent as stop:
            sent[path] = stop.sent
    matched = len(sent) == GROUP_SIZE and len({len(values) for values in sent.values()}) == 1
    reduce = _total_of(sent) if matched else _no_other_rank
    return {path: run(path, reduce) for path in LOAD_PATHS}


def _total_of(sent: dict[str, list[Any]]) -> Any:
    """What every rank's all-reduce returns: the sum of what each rank sent."""
    total = [sum(values) for values in zip(*sent.values(), strict=True)]
    return lambda _sent: total


def _join_group(rank: int, init_method: str) -> None:
    import datetime

    import torch.distributed as dist

    dist.init_process_group(
        GROUP_BACKEND,
        init_method=init_method,
        rank=rank,
        world_size=GROUP_SIZE,
        timeout=datetime.timedelta(seconds=GROUP_TIMEOUT_SECONDS),
    )


def _loader_calls(
    repo: Path,
    out: Path,
    cases: dict[str, list[str]],
    *,
    real: bool,
    local_dirs: dict[str, list[str]] | None = None,
    group: tuple[int, str] | None = None,
) -> int:
    import torch
    from hydra import compose, initialize_config_dir

    torch.set_num_threads(1)
    with initialize_config_dir(version_base="1.2", config_dir=str(repo / "src/conf")):
        configs = {
            name: compose(config_name="config", overrides=list(overrides))
            for name, overrides in cases.items()
        }

    import src.config as config_module
    import src.model as model_module
    import src.train as train_module

    _check_origins((config_module, model_module, train_module), repo)
    if local_dirs is not None and set(local_dirs) - set(cases):
        raise SystemExit(
            f"--local-dirs names unknown cases: {sorted(set(local_dirs) - set(cases))}"
        )
    if group is not None:
        _join_group(*group)
    results = {}
    try:
        for name, cfg in configs.items():
            model_config = train_module.build_model_config(cfg)
            record = _model_config_record(model_config)
            record["llm_backbone_snapshot"] = getattr(model_config, "llm_backbone_snapshot", ABSENT)
            if local_dirs is None:
                paths = {
                    path: _record_backbone_loads(
                        model_module, model_config, repo, local_rank=local_rank, real=real
                    )
                    for path, local_rank in LOAD_PATHS.items()
                }
            else:
                paths = _group_loads(
                    model_module,
                    model_config,
                    repo,
                    out / "cwd" / name,
                    local_dirs.get(name, []),
                    real=real,
                    group_rank=None if group is None else group[0],
                )
            results[name] = {"model_config": record, "paths": paths}
    finally:
        if group is not None:
            torch.distributed.destroy_process_group()
    summary = {"cases": results}
    (out / "probe.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the probe and write ``probe.json`` (and ``tensors.pt``) into ``--out``."""
    args = _parse(argv)
    repo = args.repo.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)
    if os.environ.get("ACCELERATE_USE_CPU") != "1":
        raise SystemExit("set ACCELERATE_USE_CPU=1 so the trainer runs on the CPU")
    sys.path.insert(0, str(repo))
    if args.loader_calls is not None:
        return _loader_calls(
            repo,
            out,
            json.loads(args.loader_calls),
            real=args.real_loader,
            local_dirs=None if args.local_dirs is None else json.loads(args.local_dirs),
            group=None if args.group_rank is None else (args.group_rank, args.group_init),
        )
    overrides = json.loads(args.overrides_json)

    from unittest import mock

    import numpy as np
    import torch
    import transformers
    from hydra import compose, initialize_config_dir

    torch.set_num_threads(1)
    with initialize_config_dir(version_base="1.2", config_dir=str(repo / "src/conf")):
        cfg = compose(config_name="config", overrides=overrides)

    import src.model as model_module
    from src.config import DYNAMIC_LENGTH_TS_PROJECTORS
    from src.data.alm_tasks import format_alm_describe
    from src.data.chatml import encode_chatml
    from src.data.collate import MultimodalCollator
    from src.train import build_model_config, build_training_config
    from src.training import trainer_zone_a

    _check_origins((model_module, trainer_zone_a), repo)

    # Seed as src/train.py does before it builds the model.
    seed = int(cfg.system.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model_config = build_model_config(cfg)
    train_config = build_training_config(cfg, model_config, str(out), seed)
    # src/train.py turns this on whenever data.mixture_preset is set.
    train_config.use_omnimodal_freeze_policy = True
    train_config.wandb_project = None

    backbone_calls: list[dict[str, Any]] = []
    tokenizer_calls: list[dict[str, Any]] = []
    original_tokenizer_loader = transformers.AutoTokenizer.from_pretrained
    patches = (
        mock.patch.object(
            transformers.AutoModelForCausalLM,
            "from_pretrained",
            _recording_backbone_loader(backbone_calls, missing=args.missing_checkpoint),
        ),
        mock.patch.object(
            transformers.AutoTokenizer,
            "from_pretrained",
            _recording_tokenizer_loader(tokenizer_calls, original_tokenizer_loader),
        ),
        mock.patch.object(model_module, "TimeSeriesEncoder", _encoder_stub("time_series")),
        mock.patch.object(model_module, "DNAEncoder", _encoder_stub("dna")),
    )
    model_config_record = _model_config_record(model_config)
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        stack.enter_context(_working_directory(repo))
        if args.missing_checkpoint:
            try:
                model_module.UnifiedTransformer(model_config)
            except Exception as exc:
                failure = {
                    "error": type(exc).__name__,
                    "message": str(exc),
                    "cause": type(exc.__cause__).__name__ if exc.__cause__ else None,
                }
            else:
                failure = {"error": None, "message": None, "cause": None}
            summary = {
                "missing_checkpoint": failure,
                "backbone_calls": backbone_calls,
                "tokenizer_calls": tokenizer_calls,
                "model_config": model_config_record,
            }
            (out / "probe.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
            return 0
        model = model_module.UnifiedTransformer(model_config)
    tokenizer = model.backbone_tokenizer
    model.tokenizer = tokenizer  # src/train.py adopts the backbone tokenizer.
    collator = MultimodalCollator(
        tokenizer,
        max_seq_length=None,
        passthrough_time_series=model_config.ts_projector in DYNAMIC_LENGTH_TS_PROJECTORS,
    )

    # Text-only forward and bounded greedy generation, in FP32 without autocast.
    model.eval()
    text_sample = encode_chatml([dict(turn) for turn in TEXT_CONVERSATION], tokenizer)
    text_batch = collator([text_sample])
    with torch.no_grad():
        text_logits, text_loss = model(text_batch)
        reference_logits = model.backbone(input_ids=text_batch["text"], use_cache=False).logits
    supervised = (text_sample["text_labels"] != -100).nonzero()
    prompt_length = int(supervised[0])
    prompt = text_sample["text"][:prompt_length]
    eos_token_id = model.backbone.generation_config.eos_token_id
    with torch.no_grad():
        generated = model.generate(
            {"text": prompt.unsqueeze(0), "_metadata": [f"{prompt_length} 0"]},
            max_new_tokens=GENERATE_TOKENS,
            do_sample=False,
        )
        naive_tokens, naive_margins = naive_greedy(
            model.backbone, prompt, GENERATE_TOKENS, int(eos_token_id)
        )

    # Trainer construction applies the omnimodal freeze policy and the groups.
    model.train()
    with mock.patch.object(trainer_zone_a.EvaluatorRegistry, "get", return_value=None):
        trainer = trainer_zone_a.ZoneATrainer(model, train_config, [])
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    names = {id(param): name for name, param in unwrapped.named_parameters()}
    groups = []
    for group in trainer.optimizer.param_groups:
        groups.append(
            {
                "name": group.get("name"),
                "lr_at_construction": group["lr"],
                "initial_lr": group.get("initial_lr"),
                "weight_decay": group["weight_decay"],
                "betas": list(group["betas"]),
                "eps": group["eps"],
                "amsgrad": group["amsgrad"],
                "maximize": group["maximize"],
                "params": [names[id(param)] for param in group["params"]],
            }
        )
    report = None
    if args.report_module:
        reporter = importlib.import_module(args.report_module)
        rows = reporter.parameter_report(unwrapped, dense_modules=("backbone",))
        report = [dataclasses.asdict(row) for row in rows]
    requires_grad = {name: param.requires_grad for name, param in unwrapped.named_parameters()}

    # One optimizer step over two micro-batches at the configured initial rates.
    for group in trainer.optimizer.param_groups:
        group["lr"] = group["initial_lr"]
    trainer.optimizer.zero_grad(set_to_none=True)
    draws = torch.Generator().manual_seed(DRAW_SEED)
    describe_samples = [
        format_alm_describe(
            {"description": description},
            torch.randn(atoms, 256, generator=draws),
            tokenizer,
            max_crystal_atoms=int(cfg.model.max_crystal_atoms),
            max_merged_length=int(cfg.model.max_merged_seq_length),
        )
        for description, atoms in DESCRIBE_RECORDS
    ]
    micro_batches = [collator(describe_samples), collator([text_sample])]
    before = {name: param.detach().clone() for name, param in unwrapped.named_parameters()}
    losses = []
    for batch in micro_batches:
        _, loss = trainer.model(batch)
        trainer.accelerator.backward(loss)
        losses.append(float(loss.detach()))
    grads = {
        name: None if param.grad is None else param.grad.detach().clone()
        for name, param in unwrapped.named_parameters()
    }
    trainer.optimizer.step()
    after = {name: param.detach().clone() for name, param in unwrapped.named_parameters()}

    input_table = unwrapped.backbone.get_input_embeddings().weight
    output_table = unwrapped.backbone.get_output_embeddings().weight
    summary = {
        "backbone_calls": backbone_calls,
        "tokenizer_calls": tokenizer_calls,
        "model_config": model_config_record,
        "tables": {
            "input": names[id(input_table)],
            "output": names[id(output_table)],
            "rows": int(input_table.shape[0]),
        },
        "trainable_token_ids": [int(token) for token in unwrapped._trainable_token_id_list],
        "encoders": sorted(unwrapped.encoders),
        "projectors": sorted(unwrapped.projectors),
        "decoders": sorted(unwrapped.decoders),
        "text_loss": float(text_loss),
        "generation": {
            "prompt_length": prompt_length,
            "generated": [int(token) for token in generated[0].tolist()],
            "naive": naive_tokens,
            "naive_margins": naive_margins,
            "eos_token_id": _jsonable(eos_token_id),
        },
        "accelerator": {
            "device": str(trainer.accelerator.device),
            "mixed_precision": str(trainer.accelerator.mixed_precision),
            "num_processes": int(trainer.accelerator.num_processes),
        },
        "groups": groups,
        "requires_grad": requires_grad,
        "micro_batch_token_ids": [_unique_ids(batch) for batch in micro_batches],
        "losses": losses,
        "report": report,
    }
    torch.save(
        {
            "before": before,
            "grads": grads,
            "after": after,
            "text_ids": text_batch["text"],
            "text_labels": text_batch["text_labels"],
            "text_logits": text_logits.detach(),
            "text_reference_logits": reference_logits.detach(),
        },
        out / "tensors.pt",
    )
    (out / "probe.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
