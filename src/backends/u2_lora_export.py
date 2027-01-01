"""Export the U2 backbone adapters in PRISM's torchtune LoRA adapter format.

PRISM's OLMo LoRA runs keep an adapter as the two files ``src/utils/lora_utils.py`` writes:

* ``lora_adapter.pt``: ``torch.save`` of a flat mapping from ``<path>.lora_a.weight``
  (``[rank, in]``) and ``<path>.lora_b.weight`` (``[out, rank]``) to tensors, ``<path>`` being the
  adapted linear's module path in the model handed to the tools. These are the keys torchtune's
  ``get_adapter_params`` gives the ``LoRALinear`` layers that ``apply_lora_torchtune`` puts in
  place of the ``nn.Linear`` layers whose leaf label is a target.
* ``lora_adapter.pt.meta.json``: ``{"rank", "alpha", "target_modules"}``. ``load_lora_adapter``
  refuses an ``expected_rank`` other than ``rank`` and ``merge_lora_into_base`` an ``alpha`` other
  than ``alpha``; alpha appears nowhere else.

``load_lora_adapter`` copies the tensors into the ``LoRALinear`` layers (``load_state_dict`` with
``strict=False``), which then return ``W x + alpha / rank * B (A x)``; ``merge_lora_into_base``
adds ``alpha / rank * B @ A`` to the weights of plain linears at the same paths. Both read the
adapter file itself, so no merged-weight file is needed or written.

The U2 adapters (:mod:`src.backends.u2_lora`) live outside the bound model. A trainer checkpoint
keeps them in ``state.pt`` as ``trainable["backbone_lora.adapters.<label>.lora_a"]`` and
``...lora_b``, ``<label>`` being the adapted linear's path in ``LLaDA2MoeModelLM`` (the class the
v1 plan binds) with its dots written as dashes. This module writes them in the format above, keyed
by those paths (``model.layers.0.attention.query_key_value.lora_a.weight``, ...), which are the
paths of the same linears in a module-calling LLaDA2-MoE model such as the HF modeling code. On such
a model ``apply_lora_torchtune(model, rank=rank, alpha=alpha, dropout=0.0,
target_modules=target_modules)`` with the sidecar's values creates a ``LoRALinear`` at every
exported path, and after ``load_lora_adapter`` each adds ``alpha / rank * B (A x)`` to its output,
as the U2 adapters add it to the same ``F.linear`` call inside U2's own forward.

Nothing is written unless every check passes. The checkpoint must hold ``backbone_lora`` tensors,
a ``lora_a`` and a ``lora_b`` of one rank and one floating dtype for each adapted linear, only
labels of adaptable linears (``query_key_value`` or ``dense`` of an attention block, ``gate_proj``,
``up_proj`` or ``down_proj`` of the dense MLP or of a shared expert) and only finite values. The
expected settings (the run's ``options.backbone_lora``, given or read from the run's
``run_manifest.json``) must have ``dropout`` 0.0 and the checkpoint's rank and targets, and must
reproduce the adapter identity the checkpoint records: a digest of the ``u2_lora.py`` bytes, the
rank, alpha, dropout, targets, labels and dtype (``U2BackboneLoRA.identity``). It is the only place
the checkpoint holds alpha, so an alpha other than the trained one is refused there. A checkpoint
trained with other ``u2_lora.py`` bytes needs their SHA-256 (``code_digest``).

Next to the three keys ``lora_utils`` reads (it ignores the others), the sidecar records the
dropout, scale, tensor dtype and module paths, the adapter file's SHA-256, the checkpoint file's
SHA-256 and its recorded identity, the ``u2_lora.py`` digest and adapter identity that were
checked, and this file's SHA-256.

Limits. ``apply_lora_torchtune`` selects linears by leaf label, so on the real U2 the targets
``gate_proj``, ``up_proj`` and ``down_proj`` also wrap every routed expert (256 in each of the 19
MoE layers): their ``lora_b`` stays zero after ``load_lora_adapter``, which leaves the outputs those
of the U2 adapters, but they add parameters and compute; ``merge_lora_into_base`` touches only the
exported paths. ``load_lora_adapter`` accepts a load that matches only some keys and
``merge_lora_into_base`` skips a missing path with a warning, so run :func:`check_fits` on the
model first. The tensors keep their trained dtype (float32 for the bfloat16 U2); a bfloat16
``LoRALinear`` or a merge into bfloat16 weights rounds the low-rank path, which U2 itself runs in
float32.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import torch
from torch import Tensor, nn

from src.backends import u2_lora
from src.backends.u2_lora import LORA_TARGETS, U2BackboneLoRA, U2LoRASettings
from src.utils import lora_utils

FORMAT: Final = "prism-u2-lora-torchtune-v1"
# The file PRISM's trainers write next to a checkpoint (trainer_zone_a, trainer_grpo).
ADAPTER_FILE: Final = "lora_adapter.pt"
# The trainer checkpoint layout of src.training.trainer_zone_a_new and the key prefix of the
# adapters' optimizer group (src.training.backend_train.LORA); the tests compare these copies.
CHECKPOINT_SCHEMA: Final = "prism.arm_workflow_checkpoint.v1"
STATE_FILE: Final = "state.pt"
RUN_FILE: Final = "run_manifest.json"
GROUP: Final = "backbone_lora"
# U2BackboneLoRA keeps one pair per adapted linear in ``adapters``, keyed by its label with dashes.
_ADAPTERS: Final = "adapters."
_PARTS: Final = ("lora_a", "lora_b")
# The adaptable linears of the LLaDA2-MoE layout (u2_lora.select_targets), by path.
_LABEL: Final = re.compile(
    r"model\.layers\.(0|[1-9][0-9]*)\."
    r"(?:attention\.(query_key_value|dense)|mlp\.(?:shared_experts\.)?(gate_proj|up_proj|down_proj))"
)
_SHA256: Final = re.compile(r"[0-9a-f]{64}")
# How many offending items a refusal lists one by one.
_LISTED: Final = 6


class U2LoRAExportError(ValueError):
    """An adapter, checkpoint or output the exporter refuses; nothing was written."""


@dataclass(frozen=True)
class ExportedAdapter:
    """U2 adapters in PRISM's torchtune format, for :func:`write_adapter`.

    ``state`` maps ``<path>.lora_a.weight`` and ``<path>.lora_b.weight`` to CPU tensors, linear by
    linear in plan order; ``meta`` is the sidecar record (``rank``, ``alpha``, ``target_modules``,
    then the provenance; :func:`write_adapter` adds the adapter file's SHA-256).
    """

    state: Mapping[str, Tensor]
    meta: Mapping[str, Any]

    @property
    def rank(self) -> int:
        """Return the adapters' rank."""
        return int(self.meta["rank"])

    @property
    def alpha(self) -> float:
        """Return the adapters' alpha (the low-rank path is scaled by ``alpha / rank``)."""
        return float(self.meta["alpha"])

    @property
    def paths(self) -> tuple[str, ...]:
        """Return the module paths of the adapted linears, in plan order."""
        return tuple(self.meta["module_paths"])


@dataclass(frozen=True)
class WrittenAdapter:
    """What :func:`write_adapter` wrote: the adapter file, its sidecar and the sidecar record."""

    adapter: Path
    meta: Path
    record: dict[str, Any]


@functools.cache
def _exporter_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def lora_identity(
    settings: U2LoRASettings, labels: Sequence[str], dtype: torch.dtype, code_digest: str
) -> str:
    """Return the identity ``U2BackboneLoRA.identity`` gives adapters of these settings.

    ``labels`` are the adapted linears' paths in plan order, ``dtype`` the adapter tensors' dtype
    and ``code_digest`` the SHA-256 of the ``u2_lora.py`` that built them. Reproducing the
    identity a checkpoint records shows that it was trained with these settings.
    """
    record = {
        "implementation": u2_lora.IMPLEMENTATION,
        "code": code_digest,
        "settings": {
            key: value for key, value in settings.record().items() if key != "learning_rate"
        },
        "labels": list(labels),
        "dtype": str(dtype),
    }
    text = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()


def _listed(items: Sequence[str]) -> str:
    text = ", ".join(items[:_LISTED])
    return text + (f" and {len(items) - _LISTED} more" if len(items) > _LISTED else "")


def _checked_settings(value: U2LoRASettings | Mapping[str, Any]) -> U2LoRASettings:
    """Return ``value`` as ``parse_settings`` gives it (as the trainer does); dropout must be 0."""
    if isinstance(value, U2LoRASettings):
        mapping: dict[str, Any] = {
            "rank": value.rank,
            "alpha": value.alpha,
            "dropout": value.dropout,
            "target_modules": list(value.targets),
        }
    elif isinstance(value, Mapping):
        mapping = dict(value)
    else:
        raise TypeError(
            f"settings must be U2LoRASettings or a mapping of options.{GROUP}; "
            f"got {type(value).__name__}"
        )
    dropout = mapping.get("dropout", 0.0)
    if isinstance(dropout, int | float) and not isinstance(dropout, bool) and dropout != 0.0:
        raise U2LoRAExportError(
            f"dropout {dropout!r}: the U2 adapters are trained without dropout "
            f"(options.{GROUP}.dropout must be 0.0), and the export would claim a LoRA whose "
            "training path differs from the one these tensors were trained on"
        )
    try:
        settings = u2_lora.parse_settings(mapping)
    except ValueError as exc:
        raise U2LoRAExportError(f"invalid adapter settings: {exc}") from exc
    if settings is None:  # parse_settings gives None only for None
        raise U2LoRAExportError("no adapter settings")
    return settings


def _plan_position(label: str) -> tuple[int, int]:
    match = _LABEL.fullmatch(label)
    if match is None:
        raise U2LoRAExportError(f"{label!r} is not an adaptable U2 linear")
    layer, attention, mlp = match.groups()
    return int(layer), LORA_TARGETS.index(attention or mlp)


def _leaf(label: str) -> str:
    return label.rsplit(".", 1)[-1]


def _pairs(tensors: Mapping[str, object]) -> list[tuple[str, Tensor, Tensor]]:
    """Return ``(label, lora_a, lora_b)`` per adapted linear, in plan order, after checking them.

    ``tensors`` holds the adapters' parameters by their key in ``U2BackboneLoRA``
    (``adapters.<label with dashes>.lora_a`` and ``.lora_b``).
    """
    found: dict[str, dict[str, Tensor]] = {}
    for key, value in tensors.items():
        head, _, part = key.rpartition(".")
        dashed = head[len(_ADAPTERS) :] if head.startswith(_ADAPTERS) else ""
        if part not in _PARTS or not dashed or "." in dashed:
            raise U2LoRAExportError(
                f"unexpected tensor {GROUP}.{key}: the adapters are kept as "
                f"{GROUP}.{_ADAPTERS}<label>.lora_a and .lora_b"
            )
        label = dashed.replace("-", ".")
        if _LABEL.fullmatch(label) is None:
            raise U2LoRAExportError(
                f"{GROUP}.{key}: {label!r} is not an adaptable U2 linear (query_key_value or "
                "dense of an attention block, gate_proj, up_proj or down_proj of the dense MLP "
                "or of a shared expert)"
            )
        if not isinstance(value, Tensor):
            raise U2LoRAExportError(f"{GROUP}.{key} is not a tensor ({type(value).__name__})")
        found.setdefault(label, {})[part] = value
    if not found:
        raise U2LoRAExportError(f"no {GROUP} tensors to export")
    incomplete = sorted(label for label, parts in found.items() if len(parts) != len(_PARTS))
    if incomplete:
        raise U2LoRAExportError(
            f"adapted linears without both lora_a and lora_b: {_listed(incomplete)}"
        )
    pairs = [
        (label, found[label]["lora_a"], found[label]["lora_b"])
        for label in sorted(found, key=_plan_position)
    ]
    first = pairs[0][1]
    rank = int(first.shape[0]) if first.dim() == 2 else 0
    dtype = first.dtype
    for label, a, b in pairs:
        if (
            rank < 1
            or a.dim() != 2
            or b.dim() != 2
            or a.shape[0] != rank
            or b.shape[1] != rank
            or min(a.shape[1], b.shape[0]) < 1
        ):
            raise U2LoRAExportError(
                f"{label}: lora_a {tuple(a.shape)} and lora_b {tuple(b.shape)} are not "
                f"[rank, in] and [out, rank] of the adapters' one rank ({rank})"
            )
        if not dtype.is_floating_point or a.dtype != dtype or b.dtype != dtype:
            raise U2LoRAExportError(
                f"{label}: lora_a is {a.dtype} and lora_b {b.dtype}; every adapter tensor must "
                f"have the first one's floating dtype ({dtype})"
            )
        if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
            raise U2LoRAExportError(f"{label}: the adapter holds non-finite values")
    return pairs


def _check_against(settings: U2LoRASettings, pairs: Sequence[tuple[str, Tensor, Tensor]]) -> None:
    rank = int(pairs[0][1].shape[0])
    if rank != settings.rank:
        raise U2LoRAExportError(
            f"rank mismatch: the adapters have rank {rank}, the settings say {settings.rank}"
        )
    adapted = {_leaf(label) for label, _, _ in pairs}
    if adapted != set(settings.targets):
        raise U2LoRAExportError(
            f"target mismatch: the adapters are on {[t for t in LORA_TARGETS if t in adapted]}, "
            f"the settings target {list(settings.targets)}"
        )


def _reroot(label: str, strip_prefix: str, key_prefix: str) -> str:
    if strip_prefix:
        if not label.startswith(strip_prefix) or label == strip_prefix:
            raise U2LoRAExportError(f"{label} does not start with strip_prefix {strip_prefix!r}")
        label = label[len(strip_prefix) :]
    return key_prefix + label


def _check_prefixes(strip_prefix: str, key_prefix: str) -> None:
    for option, value in (("strip_prefix", strip_prefix), ("key_prefix", key_prefix)):
        if not isinstance(value, str) or (
            value and (not value.endswith(".") or ".." in value or value.startswith("."))
        ):
            raise U2LoRAExportError(
                f"{option} must be empty or dotted module path segments ending in '.', "
                f"such as 'model.'; got {value!r}"
            )


def _build(
    settings: U2LoRASettings,
    pairs: Sequence[tuple[str, Tensor, Tensor]],
    *,
    code_digest: str,
    identity: str,
    checkpoint: Mapping[str, Any] | None,
    strip_prefix: str,
    key_prefix: str,
) -> ExportedAdapter:
    state: dict[str, Tensor] = {}
    paths: list[str] = []
    for label, a, b in pairs:
        path = _reroot(label, strip_prefix, key_prefix)
        # Own, contiguous CPU storage: torch.save writes whole storages.
        state[f"{path}.lora_a.weight"] = a.detach().to("cpu", copy=True).contiguous()
        state[f"{path}.lora_b.weight"] = b.detach().to("cpu", copy=True).contiguous()
        paths.append(path)
    dtype = pairs[0][1].dtype
    meta: dict[str, Any] = {
        # The keys save_lora_adapter writes; load_lora_adapter and merge_lora_into_base read them.
        "rank": settings.rank,
        "alpha": settings.alpha,
        "target_modules": list(settings.targets),
        # Added by this exporter.
        "dropout": settings.dropout,
        "scale": settings.scale,
        "dtype": str(dtype).removeprefix("torch."),
        "format": FORMAT,
        "model_class": "LLaDA2MoeModelLM",
        "strip_prefix": strip_prefix,
        "key_prefix": key_prefix,
        "module_paths": paths,
        "u2_lora": {
            "implementation": u2_lora.IMPLEMENTATION,
            "code_sha256": code_digest,
            "identity": identity,
        },
        "checkpoint": None if checkpoint is None else dict(checkpoint),
        "exporter_sha256": _exporter_digest(),
        "torch": torch.__version__,
    }
    return ExportedAdapter(state, meta)


def adapter_from_lora(
    lora: U2BackboneLoRA, *, strip_prefix: str = "", key_prefix: str = ""
) -> ExportedAdapter:
    """Return attached adapters (``U2Backend.backbone_lora``) in PRISM's torchtune format.

    The keys are the adapted linears' paths in ``LLaDA2MoeModelLM``; ``strip_prefix`` (for
    example ``"model."`` for a model rooted at ``LLaDA2MoeModel``) is removed from every path
    and ``key_prefix`` put in front. The adapters' settings must have dropout 0.0.
    """
    if not isinstance(lora, U2BackboneLoRA):
        raise TypeError(f"lora must be a U2BackboneLoRA; got {type(lora).__name__}")
    _check_prefixes(strip_prefix, key_prefix)
    settings = _checked_settings(lora.settings)
    pairs = _pairs(lora.state_dict())
    if tuple(label for label, _, _ in pairs) != tuple(lora.labels):
        raise U2LoRAExportError("the adapters' tensors do not match their labels")
    _check_against(settings, pairs)
    return _build(
        settings,
        pairs,
        code_digest=u2_lora._code_digest(),
        identity=lora.identity(),
        checkpoint=None,
        strip_prefix=strip_prefix,
        key_prefix=key_prefix,
    )


def _state_path(checkpoint: str | os.PathLike[str]) -> Path:
    path = Path(checkpoint)
    return path / STATE_FILE if path.is_dir() else path


def _run_settings(manifest: Path, config_digest: object) -> Any:
    """Return ``options.backbone_lora`` of the run manifest of the run that wrote a checkpoint."""
    try:
        record = json.loads(manifest.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise U2LoRAExportError(
            f"no adapter settings were given and there is no {manifest}; give the run's "
            f"options.{GROUP} (rank, alpha and target_modules) or its {RUN_FILE}"
        ) from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise U2LoRAExportError(f"cannot read {manifest}: {exc}") from exc
    if not isinstance(record, Mapping) or record.get("config_digest") != config_digest:
        raise U2LoRAExportError(
            f"{manifest} is not the run manifest of the run that wrote this checkpoint "
            "(its config_digest differs from the checkpoint's)"
        )
    config = record.get("config")
    options = config.get("options") if isinstance(config, Mapping) else None
    value = options.get(GROUP) if isinstance(options, Mapping) else None
    if value is None:
        raise U2LoRAExportError(f"{manifest} sets no options.{GROUP}: the run trained no adapter")
    return value


def adapter_from_checkpoint(
    checkpoint: str | os.PathLike[str],
    settings: U2LoRASettings | Mapping[str, Any] | None = None,
    *,
    run_manifest: str | os.PathLike[str] | None = None,
    code_digest: str | None = None,
    strip_prefix: str = "",
    key_prefix: str = "",
) -> ExportedAdapter:
    """Return the adapters of a trainer checkpoint in PRISM's torchtune format, after checking them.

    ``checkpoint`` is a checkpoint directory (``<run>/checkpoints/step-NNNNNN``) or its
    ``state.pt``, which is loaded with ``weights_only=True``. ``settings`` are the run's
    ``options.backbone_lora`` (``U2LoRASettings`` or the mapping); without them they are read from
    ``run_manifest`` (default: the ``run_manifest.json`` two levels above the checkpoint
    directory), which must carry the checkpoint's config digest. ``code_digest`` is the SHA-256 of
    the ``u2_lora.py`` that trained the checkpoint (default: this tree's). The checks are those of
    the module docstring; ``strip_prefix`` and ``key_prefix`` are those of
    :func:`adapter_from_lora`.
    """
    _check_prefixes(strip_prefix, key_prefix)
    if settings is not None and run_manifest is not None:
        raise U2LoRAExportError("give the adapter settings or a run manifest, not both")
    code = u2_lora._code_digest() if code_digest is None else code_digest
    if not isinstance(code, str) or _SHA256.fullmatch(code) is None:
        raise U2LoRAExportError(f"code_digest must be 64 lowercase hex digits; got {code!r}")
    path = _state_path(checkpoint)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    try:
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise U2LoRAExportError(f"{path} does not load with weights_only=True: {exc}") from exc
    if not isinstance(state, Mapping) or state.get("schema") != CHECKPOINT_SCHEMA:
        schema = state.get("schema") if isinstance(state, Mapping) else type(state).__name__
        raise U2LoRAExportError(
            f"{path} is not a trainer checkpoint (schema {schema!r}, expected {CHECKPOINT_SCHEMA})"
        )
    trainable = state.get("trainable")
    if not isinstance(trainable, Mapping):
        raise U2LoRAExportError(f"{path} holds no trainable tensors")
    prefix = GROUP + "."
    tensors = {
        key[len(prefix) :]: value for key, value in trainable.items() if key.startswith(prefix)
    }
    if not tensors:
        raise U2LoRAExportError(
            f"{path} holds no {GROUP} tensors: the run trained no backbone adapter "
            f"(options.{GROUP} unset), so there is nothing to export"
        )
    recorded = state.get("identity")
    identity = recorded.get(GROUP) if isinstance(recorded, Mapping) else None
    if not isinstance(identity, str):
        raise U2LoRAExportError(f"{path} records no {GROUP} identity for its adapter tensors")
    if settings is None:
        manifest = (
            path.parent.parent.parent / RUN_FILE if run_manifest is None else Path(run_manifest)
        )
        settings = _run_settings(manifest, state.get("config_digest"))
    checked = _checked_settings(settings)
    pairs = _pairs(tensors)
    _check_against(checked, pairs)
    labels = [label for label, _, _ in pairs]
    expected = lora_identity(checked, labels, pairs[0][1].dtype, code)
    if expected != identity:
        raise U2LoRAExportError(
            f"the checkpoint's {GROUP} identity {identity} is not the identity of rank "
            f"{checked.rank}, alpha {checked.alpha}, dropout {checked.dropout}, targets "
            f"{list(checked.targets)}, these {len(labels)} linears in dtype {pairs[0][1].dtype} "
            f"and u2_lora code sha256 {code} ({expected}): it was trained with another alpha "
            f"(give the run's options.{GROUP}) or another u2_lora.py (give its SHA-256 as "
            "code_digest), or it lacks adapters it trained"
        )
    record = {
        "file": STATE_FILE,
        "step_dir": path.parent.name,
        "sha256": digest,
        "schema": CHECKPOINT_SCHEMA,
        "arm": state.get("arm"),
        "next_window": state.get("next_window"),
        "stepped_windows": state.get("stepped_windows"),
        "config_digest": state.get("config_digest"),
        "plan_digest": state.get("plan_digest"),
        "manifest_digest": state.get("manifest_digest"),
        "identity": dict(recorded) if isinstance(recorded, Mapping) else None,
    }
    return _build(
        checked,
        pairs,
        code_digest=code,
        identity=identity,
        checkpoint=record,
        strip_prefix=strip_prefix,
        key_prefix=key_prefix,
    )


def _temporary(path: Path) -> Path:
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(handle)
    return Path(name)


def write_adapter(
    adapter: ExportedAdapter, path: str | os.PathLike[str], *, overwrite: bool = False
) -> WrittenAdapter:
    """Write ``adapter`` to ``path`` and its sidecar to ``<path>.meta.json``.

    ``path`` is a ``.pt`` file path (missing parent directories are created) or an existing
    directory, which gets ``lora_adapter.pt``, the file PRISM's trainers write. Existing files
    are refused unless ``overwrite``. Both files go to temporary files first; the sidecar is moved
    in place before the adapter, and a replaced adapter is removed first, so an interrupted write
    never leaves an adapter next to another adapter's sidecar.
    """
    if not isinstance(adapter, ExportedAdapter):
        raise TypeError(f"adapter must be an ExportedAdapter; got {type(adapter).__name__}")
    target = Path(path)
    if target.is_dir():
        target = target / ADAPTER_FILE
    elif target.suffix != ".pt":
        raise U2LoRAExportError(
            f"{target} is neither an existing directory nor a .pt file path for the adapter"
        )
    meta_path = Path(lora_utils._meta_path(str(target)))
    existing = [item.name for item in (target, meta_path) if item.exists()]
    if existing and not overwrite:
        raise U2LoRAExportError(
            f"{' and '.join(existing)} already exist in {target.parent}; pass overwrite to "
            "replace them"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: list[Path] = []
    try:
        adapter_tmp = _temporary(target)
        temporary.append(adapter_tmp)
        torch.save(dict(adapter.state), adapter_tmp)
        record = {
            **adapter.meta,
            "adapter_file": target.name,
            "adapter_sha256": hashlib.sha256(adapter_tmp.read_bytes()).hexdigest(),
        }
        meta_tmp = _temporary(meta_path)
        temporary.append(meta_tmp)
        meta_tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if target.exists():
            target.unlink()
        os.replace(meta_tmp, meta_path)
        os.replace(adapter_tmp, target)
    finally:
        for item in temporary:
            item.unlink(missing_ok=True)
    return WrittenAdapter(target, meta_path, record)


def _shape(value: object) -> tuple[int, ...] | None:
    return tuple(value.shape) if isinstance(value, Tensor) else None


ROUTES = ("load", "merge")


def check_fits(
    model: nn.Module, adapter: ExportedAdapter | str | os.PathLike[str], *, route: str
) -> int:
    """Refuse ``model`` unless it holds every exported linear at its path, with its shape.

    ``route`` is the tool that follows: ``"load"`` (``load_lora_adapter``) needs a ``LoRALinear``
    at every exported path, since a plain linear has no ``lora_`` keys and its part of the adapter
    would be dropped with only a warning; ``"merge"`` (``merge_lora_into_base``) needs a plain
    linear at every path, since it skips a ``LoRALinear`` with only a warning.

    Run it before ``load_lora_adapter`` or ``merge_lora_into_base``: the first refuses only a
    load that matches no key, and the second skips a missing linear with a warning, so a model
    rooted elsewhere would lose part of the adapter. A linear passes as an ``nn.Linear`` with a
    ``[out, in]`` weight or as a ``LoRALinear`` whose ``lora_a`` and ``lora_b`` also have the
    exported shapes and whose ``alpha / rank`` is the adapter's (``load_lora_adapter`` checks the
    rank only). ``adapter`` is an :class:`ExportedAdapter` or a written adapter file (its sidecar
    gives alpha and rank; without one the scale is not checked). Returns how many linears were
    checked.
    """
    if route not in ROUTES:
        raise U2LoRAExportError(f"route must be one of {ROUTES}, got {route!r}")
    if isinstance(adapter, ExportedAdapter):
        state: Mapping[str, Any] = adapter.state
        meta: Mapping[str, Any] = adapter.meta
    else:
        state = torch.load(Path(adapter), map_location="cpu", weights_only=True)
        meta = lora_utils._load_adapter_meta(str(adapter)) or {}
    alpha, rank = meta.get("alpha"), meta.get("rank")
    scale = float(alpha) / rank if isinstance(alpha, int | float) and type(rank) is int else None
    suffix = ".lora_a.weight"
    paths = [key[: -len(suffix)] for key in state if key.endswith(suffix)]
    if not paths:
        raise U2LoRAExportError("the adapter holds no lora_a tensors")
    problems: list[str] = []
    for path in paths:
        a, b = state[path + suffix], state.get(f"{path}.lora_b.weight")
        if not isinstance(b, Tensor):
            problems.append(f"{path}: the adapter has no lora_b.weight")
            continue
        try:
            module = model.get_submodule(path)
        except AttributeError:
            problems.append(f"{path}: not in the model")
            continue
        weight = getattr(module, "weight", None)
        want = (int(b.shape[0]), int(a.shape[1]))
        if _shape(weight) != want:
            problems.append(f"{path}: weight {_shape(weight)} is not {want}")
            continue
        low = getattr(module, "lora_a", None)
        if route == "merge" and isinstance(low, nn.Module):
            problems.append(f"{path}: a LoRALinear, which merge_lora_into_base skips")
            continue
        if route == "load" and not isinstance(low, nn.Module):
            problems.append(
                f"{path}: a plain linear, which load_lora_adapter cannot load into "
                "(wrap it with apply_lora_torchtune first)"
            )
            continue
        if isinstance(low, nn.Module):
            high = getattr(module, "lora_b", None)
            got = (_shape(getattr(low, "weight", None)), _shape(getattr(high, "weight", None)))
            exported = (tuple(a.shape), tuple(b.shape))
            if got != exported:
                problems.append(f"{path}: LoRA shapes {got} are not {exported}")
                continue
            own_alpha, own_rank = getattr(module, "alpha", None), getattr(module, "rank", None)
            if (
                scale is not None
                and isinstance(own_alpha, int | float)
                and type(own_rank) is int
                and own_rank > 0
                and float(own_alpha) / own_rank != scale
            ):
                problems.append(
                    f"{path}: LoRA scale {own_alpha} / {own_rank} is not the adapter's "
                    f"{alpha} / {rank}"
                )
    if problems:
        raise U2LoRAExportError(
            f"the model does not fit the adapter ({len(problems)} of {len(paths)} linears): "
            + _listed(problems)
        )
    return len(paths)


__all__ = [
    "ADAPTER_FILE",
    "CHECKPOINT_SCHEMA",
    "FORMAT",
    "GROUP",
    "RUN_FILE",
    "STATE_FILE",
    "ExportedAdapter",
    "U2LoRAExportError",
    "WrittenAdapter",
    "adapter_from_checkpoint",
    "adapter_from_lora",
    "check_fits",
    "lora_identity",
    "write_adapter",
]
