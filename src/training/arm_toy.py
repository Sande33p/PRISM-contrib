"""CPU toy arms and synthetic data for the dry run of ``src.training.arm_workflow``.

Nothing here loads weights or touches the network. The toy model is a frozen
embedding and head (the stand-in for a frozen language model), one trainable
connector from a small evidence vector, and one trainable head per structured
decoder. Each toy arm computes its text objective with the arm's own loss
structure, so the three arms differ the way the benchmark arms do:

* ``olmo_pr21_ar``: shifted cross-entropy over the assistant tokens.
* ``u2_native``: same-position masked cross-entropy through the public
  ``masked_categorical_sums`` helper, with a corruption plan drawn up front from
  the record's augmentation seed (so the supervision counts are known before any
  forward pass).
* ``nemotron_diffusion_14b``: a causal term plus a block-diffusion term, each its
  own component with its own denominator; the diffusion term weighs targets by
  ``1 / p`` and its coefficient is the component weight.

The numbers are interface checks only; they say nothing about the real backends.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.backends.nemotron_joint_sft import (
    DEFAULT_DIFFUSION_COEFFICIENT,
    DEFAULT_EPS,
    corruption_probability,
)
from src.benchmark import plan as bplan
from src.data import split_manifest as sm
from src.data.replay_trace import ScheduleRecord
from src.objectives.masked_categorical import masked_categorical_sums
from src.training.reduction import ComponentTerm

VOCAB = 32
MASK_ID = VOCAB - 1
DIM = 12
EVIDENCE_DIM = 5
PROMPT_LEN = 3
IGNORE = -100
CAUSAL = "nemotron_causal_ce"
DIFFUSION = "nemotron_block_diffusion"
ALIGNMENT = "nemotron_masked_alignment"


# --------------------------------------------------------------------------------------------
# Synthetic examples
# --------------------------------------------------------------------------------------------


def _unit_floats(key: str, count: int) -> list[float]:
    """Return ``count`` stable floats in [-1, 1) derived from a string key."""
    out: list[float] = []
    block = 0
    while len(out) < count:
        digest = hashlib.sha256(f"{key}|{block}".encode()).digest()
        out.extend(int.from_bytes(digest[i : i + 4], "big") / 2**31 - 1.0 for i in range(0, 32, 4))
        block += 1
    return out[:count]


class SyntheticProvider:
    """Deterministic examples built from a stable example ID (no data, no weights)."""

    def load(self, record: ScheduleRecord) -> dict[str, Any]:
        """Return the example the plan assigns to ``record``."""
        return self.example(record.example_id, record.source)

    def example(self, example_id: str, task: str) -> dict[str, Any]:
        """Return the example with this ID, for the task whose stream carries it."""
        values = _unit_floats(example_id, 64)
        answer_len = 3 + int((values[0] + 1.0) * 1.5)
        count = PROMPT_LEN + answer_len
        tokens = [1 + int((values[1 + i] + 1.0) * 0.5 * (VOCAB - 3)) for i in range(count)]
        evidence = [] if task == "text_lm" else values[20 : 20 + EVIDENCE_DIM]
        return {
            "example_id": example_id,
            "task": task,
            "tokens": tokens,
            "prompt_len": PROMPT_LEN,
            "evidence": evidence or [0.0] * EVIDENCE_DIM,
            "target": values[30:34],
            "valid": [v > -0.4 for v in values[40:44]],
        }


class ToyBatchError(ValueError):
    """A toy example or batch is malformed."""


# --------------------------------------------------------------------------------------------
# The toy model
# --------------------------------------------------------------------------------------------


class ToyModel(nn.Module):
    """A frozen embedding and head, one trainable connector, trainable structured heads."""

    def __init__(self, seed: int, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)

        def init(*shape: int) -> Tensor:
            return (torch.randn(*shape, generator=generator, dtype=torch.float64) * 0.3).to(dtype)

        self.embed = nn.Embedding(VOCAB, DIM, dtype=dtype)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False, dtype=dtype)
        self.connector = nn.Linear(EVIDENCE_DIM, DIM, bias=False, dtype=dtype)
        self.crystal = nn.Linear(DIM, 3, dtype=dtype)
        self.time_series = nn.Linear(DIM, 4, dtype=dtype)
        self.dna_expression = nn.Linear(DIM, 1, dtype=dtype)
        with torch.no_grad():
            for module in (self.embed, self.lm_head, self.connector, self.crystal):
                for parameter in module.parameters():
                    parameter.copy_(init(*parameter.shape))
            for module in (self.time_series, self.dna_expression):
                for parameter in module.parameters():
                    parameter.copy_(init(*parameter.shape))
        for module in (self.embed, self.lm_head):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def hidden(self, tokens: Tensor, evidence: Tensor) -> Tensor:
        """Return per-position states for one example."""
        return torch.tanh(self.embed(tokens) + self.connector(evidence))


# --------------------------------------------------------------------------------------------
# Toy arms
# --------------------------------------------------------------------------------------------


@dataclass
class ToyPrepared:
    """One microbatch after collation: the IDs it carries, counts and tensors."""

    carried_ids: tuple[str, ...]
    counts: Mapping[str, float]
    payload: list[dict[str, Any]]


def _tensor(example: Mapping[str, Any], key: str, dtype: torch.dtype) -> Tensor:
    return torch.tensor(example[key], dtype=dtype)


class ToyArm:
    """One toy arm: a model plus the arm's text objective and the shared structured heads."""

    backend_of = {
        bplan.REFERENCE_ARM: "hf_ar",
        bplan.U2_ARM: "u2_native",
        bplan.NEMOTRON_ARM: "nemotron_diffusion",
    }

    def __init__(
        self,
        arm: str,
        *,
        seed: int,
        objective: str | None = None,
        options: Mapping[str, Any] | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if arm not in bplan.ARMS:
            raise ToyBatchError(f"unknown arm {arm!r}")
        spec = next(item for item in bplan.ARM_SPECS if item.name == arm)
        self.arm = arm
        self.objective = objective or spec.objective
        self.options = dict(options or {})
        self.dtype = dtype
        self.model = ToyModel(seed, dtype)
        self.eps = float(self.options.get("eps", DEFAULT_EPS))
        self.coefficient = float(
            self.options.get("diffusion_coefficient", DEFAULT_DIFFUSION_COEFFICIENT)
        )
        if arm == bplan.NEMOTRON_ARM:
            if self.objective == bplan.SENSITIVITY_POLICY:
                self.text_components: tuple[str, ...] = (ALIGNMENT,)
            elif self.objective == "nemotron_joint_sft":
                self.text_components = (CAUSAL, DIFFUSION)
            else:
                raise ToyBatchError(f"unknown nemotron objective {self.objective!r}")
        elif self.objective != spec.objective:
            raise ToyBatchError(f"{arm} trains {spec.objective!r}, not {self.objective!r}")
        else:
            self.text_components = ("text",)
        self.components = (*self.text_components, "alm_edit", "scits_forecast", "dream_expr")

    # -- identity and parameters ---------------------------------------------------------

    def identity(self) -> dict[str, str]:
        """Return what a checkpoint must match before it is loaded."""
        return {
            "arm": self.arm,
            "backend": self.backend_of[self.arm],
            "objective": self.objective,
            "implementation": "toy-cpu-v1",
            "dtype": str(self.dtype),
            "components": ",".join(self.components),
        }

    def trainable_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return the trainable parameters by group; ``connector`` takes the connector rate."""
        model = self.model
        return {
            "connector": list(model.connector.parameters()),
            "decoder.crystal": list(model.crystal.parameters()),
            "decoder.time_series": list(model.time_series.parameters()),
            "decoder.dna_expression": list(model.dna_expression.parameters()),
        }

    def component_parameters(self) -> dict[str, list[nn.Parameter]]:
        """Return the parameters each loss component can reach."""
        groups = self.trainable_groups()
        shared = groups["connector"]
        table = {name: list(shared) for name in self.text_components}
        table["alm_edit"] = shared + groups["decoder.crystal"]
        table["scits_forecast"] = shared + groups["decoder.time_series"]
        table["dream_expr"] = shared + groups["decoder.dna_expression"]
        return table

    def objective_weights(self) -> dict[str, float]:
        """Return the objective's own coefficients (applied once, as component weights)."""
        if self.arm == bplan.NEMOTRON_ARM and self.objective == "nemotron_joint_sft":
            return {CAUSAL: 1.0, DIFFUSION: self.coefficient}
        return {}

    def trainable_state(self) -> dict[str, Tensor]:
        """Return a copy of every trainable tensor."""
        return {
            f"{group}.{index}": parameter.detach().clone()
            for group, params in self.trainable_groups().items()
            for index, parameter in enumerate(params)
        }

    def load_trainable_state(self, state: Mapping[str, Tensor]) -> None:
        """Assign trainable tensors after checking every key, shape and dtype first."""
        own = {
            f"{group}.{index}": parameter
            for group, params in self.trainable_groups().items()
            for index, parameter in enumerate(params)
        }
        if set(state) != set(own):
            raise ToyBatchError(
                f"trainable keys differ: missing {sorted(set(own) - set(state))}, "
                f"unexpected {sorted(set(state) - set(own))}"
            )
        for key, parameter in own.items():
            value = state[key]
            if tuple(value.shape) != tuple(parameter.shape) or value.dtype != parameter.dtype:
                raise ToyBatchError(f"trainable tensor {key!r} has the wrong shape or dtype")
        with torch.no_grad():
            for key, parameter in own.items():
                parameter.copy_(state[key])

    # -- batches -------------------------------------------------------------------------

    def prepare(
        self, records: Sequence[ScheduleRecord], examples: Sequence[Mapping[str, Any]]
    ) -> ToyPrepared:
        """Collate one homogeneous microbatch and fix its corruption plan and counts."""
        if len(records) != len(examples):
            raise ToyBatchError("one example per record is required")
        payload: list[dict[str, Any]] = []
        counts: dict[str, float] = dict.fromkeys(self.components, 0.0)
        for record, example in zip(records, examples, strict=True):
            item = self._collate(record, example)
            payload.append(item)
            for name, value in item["counts"].items():
                counts[name] += value
        return ToyPrepared(
            carried_ids=tuple(item["id"] for item in payload),
            counts={name: value for name, value in counts.items() if value > 0.0},
            payload=payload,
        )

    def _collate(self, record: ScheduleRecord, example: Mapping[str, Any]) -> dict[str, Any]:
        tokens = torch.tensor(example["tokens"], dtype=torch.long)
        start = int(example["prompt_len"])
        task = record.source
        item: dict[str, Any] = {
            "id": str(example["example_id"]),
            "task": task,
            "tokens": tokens,
            "start": start,
            "evidence": _tensor(example, "evidence", self.dtype),
            "counts": {},
        }
        if task in bplan.TASK_ROUTES and bplan.TASK_ROUTES[task] == ("text",):
            item.update(self._corruption(record, tokens, start))
        elif task == "alm_edit":
            item["counts"] = {"alm_edit": 1.0}
            item["target"] = _tensor(example, "target", self.dtype)[:3]
        elif task == "scits_forecast":
            valid = torch.tensor(example["valid"], dtype=torch.bool)
            item["target"] = _tensor(example, "target", self.dtype)
            item["valid"] = valid
            item["counts"] = {"scits_forecast": float(valid.sum())}
        elif task == "dream_expr":
            item["counts"] = {"dream_expr": 1.0}
            item["target"] = _tensor(example, "target", self.dtype)[:1]
        else:
            raise ToyBatchError(f"unknown task {task!r}")
        return item

    def _corruption(self, record: ScheduleRecord, tokens: Tensor, start: int) -> dict[str, Any]:
        """Draw the arm's corruption plan from the record's seed; return plan and counts."""
        answer = tokens.shape[0] - start
        generator = torch.Generator().manual_seed(int(record.augmentation_seed))
        out: dict[str, Any] = {}
        if self.arm == bplan.REFERENCE_ARM:
            out["counts"] = {"text": float(answer)}
        elif self.arm == bplan.U2_ARM:
            masked = torch.rand(answer, generator=generator) < 0.5
            out["masked"] = masked
            out["counts"] = {"text": float(masked.sum())}
        else:
            t = torch.rand(1, generator=generator, dtype=torch.float64).clamp(self.eps, 1.0)
            probability = float(corruption_probability(t, self.eps))
            masked = torch.rand(answer, generator=generator, dtype=torch.float64) < probability
            out["masked"] = masked
            out["probability"] = probability
            weight = float(masked.sum()) / probability
            if self.objective == bplan.SENSITIVITY_POLICY:
                out["counts"] = {ALIGNMENT: weight}
            else:
                out["counts"] = {CAUSAL: float(answer), DIFFUSION: weight}
        return out

    # -- loss terms ----------------------------------------------------------------------

    def forward_terms(self, prepared: ToyPrepared) -> list[ComponentTerm]:
        """Run the toy model and return one term per component present in the microbatch."""
        sums: dict[str, tuple[Tensor, float]] = {}

        def add(name: str, numerator: Tensor, count: float) -> None:
            if name in sums:
                sums[name] = (sums[name][0] + numerator, sums[name][1] + count)
            else:
                sums[name] = (numerator, count)

        for item in prepared.payload:
            task = item["task"]
            if "masked" in item or task in ("text_lm", "alm_core", "scits_qa", "kegg_qa"):
                self._text_terms(item, add)
            else:
                self._structured_terms(item, add)
        terms = []
        for name, (numerator, count) in sums.items():
            terms.append(
                ComponentTerm(name, numerator, torch.tensor(count, dtype=numerator.dtype).detach())
            )
        return terms

    def _text_terms(self, item: Mapping[str, Any], add: Any) -> None:
        tokens: Tensor = item["tokens"]
        start: int = item["start"]
        evidence: Tensor = item["evidence"]
        zero = self.model.connector.weight.sum() * 0.0
        if self.arm == bplan.REFERENCE_ARM:
            logits = self.model.lm_head(self.model.hidden(tokens, evidence))
            labels = tokens.clone()
            labels[:start] = IGNORE
            shifted = F.cross_entropy(logits[:-1], labels[1:], ignore_index=IGNORE, reduction="sum")
            supervised = float((labels[1:] != IGNORE).sum())
            # The first answer token is predicted from the last prompt position.
            add("text", shifted + zero, supervised)
            return
        masked: Tensor = item["masked"]
        inputs = tokens.clone()
        answer_inputs = inputs[start:]
        answer_inputs[masked] = MASK_ID
        inputs[start:] = answer_inputs
        labels = torch.full_like(tokens, IGNORE)
        labels[start:][masked] = tokens[start:][masked]
        logits = self.model.lm_head(self.model.hidden(inputs, evidence))
        if self.arm == bplan.U2_ARM:
            weights = torch.ones(tokens.shape, dtype=self.dtype)
            sums = masked_categorical_sums(logits, labels, weights)
            add("text", sums.numerator, float(sums.effective_weight))
            return
        probability = item["probability"]
        weights = torch.full(tokens.shape, 1.0 / probability, dtype=self.dtype)
        sums = masked_categorical_sums(logits, labels, weights)
        if self.objective == bplan.SENSITIVITY_POLICY:
            add(ALIGNMENT, sums.numerator, float(sums.effective_weight))
            return
        clean = self.model.lm_head(self.model.hidden(tokens, evidence))
        causal_labels = tokens.clone()
        causal_labels[:start] = IGNORE
        causal = F.cross_entropy(
            clean[:-1], causal_labels[1:], ignore_index=IGNORE, reduction="sum"
        )
        add(CAUSAL, causal + zero, float((causal_labels[1:] != IGNORE).sum()))
        add(DIFFUSION, sums.numerator, float(sums.effective_weight))

    def _structured_terms(self, item: Mapping[str, Any], add: Any) -> None:
        hidden = self.model.hidden(item["tokens"], item["evidence"]).mean(dim=0)
        task = item["task"]
        if task == "alm_edit":
            error = self.model.crystal(hidden) - item["target"]
            add("alm_edit", (error**2).sum(), 1.0)
        elif task == "scits_forecast":
            error = self.model.time_series(hidden) - item["target"]
            valid: Tensor = item["valid"]
            add("scits_forecast", ((error**2) * valid).sum(), float(valid.sum()))
        else:
            error = self.model.dna_expression(hidden) - item["target"]
            add("dream_expr", (error**2).sum(), 1.0)


def toy_adapter(config: Any) -> ToyArm:
    """Build the toy arm a workflow config selects (the dry-run adapter factory)."""
    options = dict(config.options)
    dtype = torch.float32 if options.pop("dtype", "float64") == "float32" else torch.float64
    objective = options.pop("objective", None) or getattr(config, "objective", None)
    return ToyArm(config.arm, seed=config.seed, objective=objective, options=options, dtype=dtype)


def toy_provider(config: Any) -> SyntheticProvider:
    """Build the synthetic example provider (the dry-run provider factory)."""
    del config
    return SyntheticProvider()


# --------------------------------------------------------------------------------------------
# A synthetic split manifest
# --------------------------------------------------------------------------------------------

_SOURCE = sm.SourceRevision("synthetic_fixture", "rev-1", "cache-rev-1")
_RELEASE = "synthetic-dry-run"


def synthetic_manifest(train_per_stream: int = 12) -> sm.SplitManifest:
    """Return a manifest of synthetic IDs for the six tasks, their buckets and ``text_lm``.

    Each ALM Edit bucket and every other task holds ``train_per_stream`` training
    examples and one final-evaluation example; ``text_lm`` is training only.
    """
    records: list[sm.SplitRecord] = []

    def add(task: str, role: str, split: str, bucket: str, index: int) -> None:
        row = f"{bucket}-{role}-{index}"
        digest = hashlib.sha256(f"{task}|{row}".encode()).hexdigest()
        records.append(
            sm.SplitRecord(
                example_id=sm.make_example_id(task, split, row),
                task=task,
                split=split,
                role=role,
                bucket=bucket,
                parent_id=sm.make_group_id("fixture", task, row),
                source=_SOURCE.name,
                shard_key=f"{task}/{split}/shard-000.jsonl",
                row_key=row,
                source_digest=digest,
                target_digest=digest[::-1],
                prompt_version="synthetic-v1",
                preprocessing="none",
            )
        )

    for task in sm.SOURCES:
        buckets = tuple(bplan.ALM_EDIT_BUCKETS) if task == "alm_edit" else ("default",)
        for bucket in buckets:
            for index in range(train_per_stream):
                add(task, "train", "train", bucket, index)
            if task != "text_lm":
                add(task, "final_eval", "test", bucket, 0)
    entries = []
    for task in sm.SOURCES:
        partitions = [sm.Partition("train", "train")]
        if task != "text_lm":
            partitions.append(sm.Partition("final_eval", "test"))
        entries.append(sm.TaskEntry(task, tuple(partitions)))
    return sm.SplitManifest(
        release=_RELEASE, sources=(_SOURCE,), tasks=tuple(entries), records=tuple(records)
    )
