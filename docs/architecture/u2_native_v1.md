# Native continuous-prefix U2 text backend (v1)

`src.backends.u2_native` conditions the InternLumina-U2 text path on frozen
encoder features. A trainable `U2ContinuousProjector` maps each valid 768-wide
feature row to one 2048-wide input embedding. Those rows are placed before
their sample's text, the frozen U2 transformer runs as a separately identified
functional composition, and the frozen text head scores the noisy answer rows.
`src.sampling.block_diffusion` is the matching greedy block sampler, and
`U2NativeAdapter` serves conditioned requests through the canonical
[reference adapter](../api/reference-text.md).

This page records the first native version: its interfaces, the
[source map](#source-map), the [versioned schemas](#versioned-schemas),
[migration](#migration) and the [evidence](#evidence-and-verification-boundary)
behind it.

Nothing here loads a checkpoint, imports an encoder, extracts data, downloads,
selects a backend or registers a factory. Callers inject a strictly loaded
`BoundCheckpoint`, a projector and features. Both U2 names in the backend
registry remain planned. The autoregressive routes, `ModalityProjector`,
decoders, connectors and their checkpoints are unchanged. The tests are
synthetic CPU wiring checks; no real-model parity, gradient or scientific
result is claimed.

Route: frozen encoder features → `U2ContinuousProjector` (FP32) → prefix rows
before each sample's text → frozen U2 functional forward → frozen LM head on
noisy type-3 rows → same-position objective, or the block sampler → canonical
`TextResult`. There is no hidden-state readout or scientific decoder here.

## Prefixes and admission

```python
from src.backends.u2_native import ContinuousPrefixV1, NativeConfigV1, split_prefix_batch

config = NativeConfigV1()  # profile "u2_split_v1", admitted modality "spectrum"
prefix = ContinuousPrefixV1(
    sample_id=0,
    features=features,  # [P, 768] FP16/BF16/FP32/FP64, caller-owned
    valid=~pad_mask,  # bool [P]; encoder pad masks are True for padding
    provenance={
        "modality": "spectrum",
        "source_revision": "...", "source_digest": "...",
        "encoder_revision": "...", "encoder_digest": "...",
        "codec_revision": "...", "codec_digest": "...",
    },
)
prefixes = split_prefix_batch(batch_features, batch_valid, sample_ids, provenances)
```

- Provenance needs the seven fields above as nonempty strings, at most 64 KiB
  in total. The modality must be admitted by the config. A modality naming
  hidden states is rejected, so caller hidden states cannot pose as features.
- Physical rows are bounded before any copy or hash: at most 273 per prefix
  (one admitted spectrum, padding included) and 768 across a training pack.
- Admission copies only the valid rows, in source order, with their source
  positions, into an owned `AdmittedPrefix`; `verify(full=True)` re-hashes it.
  Invalid rows are dropped before projection, never zero-filled.
- A missing modality is explicit: pass `None`, or omit the sample, and that
  sample takes the exact text-only path. An all-invalid prefix is rejected.
  There is no learned missing-modality token.
- Inference also bounds prefix storage to 2 MiB per request, 128 MiB per
  adapter and 128 entries. A new request's exact snapshot size is charged
  before any feature byte is copied, so snapshots still being copied count
  against the adapter bound, and a failed copy releases its charge once.

`NativeConfigV1` bounds default to these ceilings and may only be lowered. The
`synthetic` profile admits source-named CPU toys for tests only.

## Native batch and visibility

```python
from src.backends.u2_native import prepare_native_batch

batch = prepare_native_batch(text_batch, {0: prefix, 1: None}, config)
```

`text_batch` is an unchanged `DenoiseBatch` (see
[denoising-text.md](../api/denoising-text.md)). `prepare_native_batch`
snapshots and revalidates it, then inserts each sample's compacted prefix
immediately before that sample's text (layout `u2_prefix_before_sample_text_v1`).
Prefix rows have positions `0..P_s-1` and are clean, unsupervised and weight
zero. Text positions, clean copies included, shift once by `P_s`. `text_rows`
and `original_to_native` map text-batch rows and source positions to native
rows.

Revalidation includes the schedule, because the mask trusts block IDs. Each
noisy turn is recompiled from its uncorrupted tokens, natural length and the
batch block size, and its block, type and loss-weight rows must be the
compiler's own, BOA, think-marker and tail rules included. Each sample's turns
must keep the compiler's order: context and noisy turns by turn ID, then the
clean copies in the same order. A batch with swapped, renumbered or shifted
block IDs, or whose `block_size` differs from the one its rows were compiled
with, is rejected before any feature copy or mask. Nothing is repaired and no
random state is drawn.

The text-to-text block of `allowed` is exactly the text batch's
`attention_allowed()`.
Mask `u2_text_observation_prefix_v1` adds two edge classes only: valid text
rows read their own sample's prefix rows, and prefix rows read each other.
Prefix rows never read text, so no answer → prefix → answer path exists, and
no sample reads another sample's prefix.

The native length `S_text + sum(valid prefix rows)` must not exceed
`config.max_positions` (768). It is checked before any feature copy or mask
allocation, and nothing is truncated, padded or dropped to fit. The batch owns
its tensors: `verify()` rejects replaced or mutated tensors, and the forward
re-hashes them.

## Functional forward and frozen state

```python
from src.backends.u2_native import U2NativeForward, native_objective
from src.modules.projector import U2ContinuousProjector
from src.objectives.masked_categorical import REFERENCE_POLICY

forward = U2NativeForward(bound_checkpoint, config)
projector = U2ContinuousProjector()
output = forward.forward(batch, projector)  # NativeLogitsV1
result = native_objective(output, policy=REFERENCE_POLICY)
result.loss.backward()  # only projector.linear receives gradients
forward.verify_frozen(full=True)
```

`U2NativeForward` admits only the source split layout it reproduces; anything
else fails at construction. It sets `requires_grad=False` on the bound
parameters, which is the only change it makes, and records names, shapes,
dtypes, flags and byte digests. `verify_frozen()` checks the binding, the flags
and that no frozen parameter holds a gradient; `full=True` re-hashes every
byte. The forward refuses inference mode and disabled gradients. It applies
the projector to every batch, so a text-only batch projects `[0, 768]` features:
its loss stays connected to the projector, and `backward()` leaves zero
projector gradients instead of failing.

The forward never calls the bound modules' `forward`, never switches them to
training mode, installs no hooks and replaces no modules. Each step is a
function over the bound weights, mapped in the [source map](#source-map) to
the pinned modeling file. This matters for the routed experts. The source's
split-layout `moe_infer` runs under `torch.no_grad()`, so the pinned eval model
still yields a nonzero projector gradient through the shared and residual
paths while dropping the routed-expert derivative. The native MoE keeps the
source dispatch order with autograd enabled, so derivatives pass through the
selected experts' outputs and the selected routing weights. Expert selection
itself is discrete and is not differentiated; router parameters stay frozen.

`NativeLogitsV1` holds dense finite logits for every valid noisy type-3 row,
with no causal shift, plus the native row indices and the labels and weights
gathered at the same rows. `observe_routing=True` adds each routed layer's
top-k indices, for observation only. `native_objective` reuses
`masked_categorical_sums` under an explicitly named policy,
`u2_reference_rank_mean_v1` or `prism_global_weighted_masked_ce_v1`. Zero
supervised weight gives a finite, connected zero with `supervised_skip`.

## Source map

`SOURCE_MAP` in `src/backends/u2_native.py` names, for each functional step,
the source function it reproduces and its lines in the pinned
[modeling file](https://github.com/InternLM/InternLumina-U2/blob/70f21c1df8fa26e514df26ba31bc061be8d3d018/models/internluminau2/modeling_internluminau2.py)
at revision `70f21c1df8fa26e514df26ba31bc061be8d3d018`. Projector checkpoints
record the map.

| Step | Source function | Lines |
|---|---|---|
| `rms_norm` | `LLaDA2MoeRMSNorm.forward` | 179-184 |
| `rotary` | `LLaDA2MoeRotaryEmbedding.forward` | 208-221 |
| `rotate_half` | `rotate_half` | 225 |
| `apply_rotary` | `apply_rotary_pos_emb` | 233 |
| `mlp` | `LLaDA2MoeMLP.forward` | 283-288 |
| `route` | `LLaDA2MoeGate.group_limited_topk` and `forward` | 313-353 |
| `moe` | `LLaDA2MoeSparseMoeBlock._forward` and `moe_infer` | 459-479, 488-519 |
| `repeat_kv` | `repeat_kv` | 523 |
| `attention` | `LLaDA2MoeSdpaAttention.forward` | 794-890 |
| `decoder_layer` | `LLaDA2MoeDecoderLayer.forward` | 1034-1057 |
| `backbone` | `LLaDA2MoeModel.forward` | 1327, 1577, 1624 |
| `selected_logits` | `LLaDA2MoeModelLM.forward`, `infer_mmu` branch | 2011-2024 |

Each step computes its source lines in eval mode. The one intended difference
is the `moe` dispatch, which keeps autograd enabled where `moe_infer` runs
under `torch.no_grad()`, as described above.

## Projector and checkpoint family

`U2ContinuousProjector` is exactly `Linear(768, 2048, bias=True)` in FP32,
1,574,912 parameters, with no normalization, activation, modality embedding,
bottleneck, LoRA or resampler. `check_u2_projector` rejects any other class,
shape, dtype, buffer or submodule. The FP32 output is cast to the backbone
dtype with autograd intact. The projection and the router's gate logits in
`route` are FP32 islands: `autocast_off` switches autocast off on their device,
so an enclosing autocast region cannot run them in BF16 or FP16.

```python
from src.backends.u2_native import (
    load_projector_checkpoint, projector_manifest, save_projector_checkpoint,
)

fields = ("modality", "encoder_revision", "encoder_digest", "codec_revision", "codec_digest")
identity = {name: prefix.provenance[name] for name in fields}
manifest = projector_manifest(
    forward, feature_identity=identity, objective_policy=REFERENCE_POLICY
)
torch.save(save_projector_checkpoint(projector, manifest), path)
restored = load_projector_checkpoint(
    torch.load(path, weights_only=True), expected_manifest=manifest
)
```

The `prism_u2_projector_v1` manifest records the projector schema and shapes,
the feature identity, the objective policy, the source map and the forward's
full binding: native implementation digest, fork and U2 pins, tokenizer, model
config, checkpoint and frozen-state digests, dtype, and mask and layout
versions. Loading requires that manifest to equal the expected one exactly and
the state to be exactly the finite FP32 CPU weight and bias with a matching
digest.

## Sampler and adapter

```python
from src.backends.text_contracts import TextRequest
from src.backends.u2_native import NativeRequestV1, U2NativeAdapter

adapter = U2NativeAdapter(bound_checkpoint, projector, config, feature_identity=identity)
request = TextRequest(request_id="r1", prompt_ids=prompt_ids, tokenizer_digest=digest)
result = adapter.generate(NativeRequestV1(request=request, prefix=prefix))  # prefix=None: text only
adapter.cancel("r1")
adapter.native_provenance("r1")  # prefix row count and content identity
```

`generate_blocks` is the admitted greedy loop of
`src/backends/u2_text_runtime.py` with an optional prefix: temperature zero, no
guidance, low-confidence reveal, every scheduled forward including quota-zero
steps, whole-block commits and no KV cache. Without a prefix it matches that
loop step for step. It checks `P + prompt + 1 + max_new_tokens` positions
against capacity before its first forward. Each forward sees the prefix,
prompt, BOA, committed blocks and the current noisy block, and runs through
`ExecutionControl.run_model_call`, so processed positions include the prefix.

The adapter copies and freezes the projector at construction. Its digest is
part of the runtime identity, so new weights need a new adapter, and old
request IDs never replay with them.

Before any feature copy, snapshot charge, binding or canonical work, the
adapter checks the request and prefix metadata, the per-request storage bound,
the feature identity and the conservative length
`P + len(prompt_ids) + 1 + max_new_tokens`, with `P` valid prefix rows,
against the bound context capacity (at most 768). A request over that bound
leaves no binding, charge or record, so its ID stays free for a corrected
request. A new request ID then gets an immutable binding, charged its exact
snapshot size under the adapter's lock. The copy is made outside the lock, 16
valid rows at a time, into one preallocated CPU destination that becomes the
binding's owned snapshot, so a device gather never coexists with a full CPU
copy. If the copy fails or is interrupted, including a size mismatch after it,
the snapshot and the tensors held by finished helper frames are dropped before
the charge and the ID are released, so a kept exception holds no uncharged
copy. A binding released after a canonical rejection drops its snapshot the
same way: a kept exception or a joined caller's frame still reaches the
binding, but no longer its copy. A duplicate caller makes no full
copy: it waits for a pending snapshot, then compares a digest streamed from
its own valid rows one 16-row chunk at a time. A reused ID with different
text or conditioning raises `RequestConflictError`; an identical one
delegates to the canonical adapter's replay and in-progress handling.
Terminal caching, cancellation and replay stay with the one canonical
`U2ReferenceAdapter`. Bindings and records share the 128-entry bound and are
never evicted.

One aggregate bound, `max_adapter_prefix_bytes`, covers adapter-created prefix
storage. Before a call with a prefix allocates its validity copy or
provenance record, it charges a scratch allowance computed from shape and
dtype alone: one byte per physical row for the validity copy, 16 for the
source map and its hashed bytes, two 16-row feature chunks (gather and device
transfer), one 16-row finiteness chunk, four 64 KiB provenance payloads and
1 KiB of headers. Provenance is sized before any value is inspected or
serialized: a raw count stops copying the caller's mapping early, and the
exact canonical size (an escape takes up to 12 bytes per character) must be at
most 64 KiB, so an oversized record builds no text. The four payloads cover
the encoder's escaped pieces and growing output, then the text with its hashed
bytes. No content check copies a value: blank fields are found with
`isspace`, the hidden-state check lowers 261 characters at a time, a modality
error quotes at most 64, and the feature-identity comparison encodes at most
twice the adapter's 256-character value. The allowance covers prechecks,
duplicate digests and the owner's copy, and is released exactly once when
admission ends, on every exit and after that scratch is dropped. At every
charge, retained and pending snapshots plus live allowances fit within the
bound, so retained prefixes are bounded by it minus live scratch. A charge
that does not fit raises `LedgerCapacityError` immediately and never waits, so
while the bound is full even a duplicate or replay of a conditioned request is
refused. The lock is held only to compare and update bindings and counters,
never across copies, hashing, model work or cancellation. The bound counts
byte payloads, not interpreter object headers or process memory.

Once created, a binding follows the six invariants listed in the
`U2NativeAdapter` docstring:

1. Identical callers share one binding; a different text or conditioning
   payload raises `RequestConflictError` before canonical work.
2. The canonical adapter rejects a tokenizer digest, an out-of-vocabulary
   prompt or a full ledger before inserting a record.
3. Replay and a live duplicate (`RequestInProgressError`) keep the binding.
4. The runtime marks the binding entered before any check or projection.
   Runtime exceptions become cached terminal receipts, a `BaseException` is
   re-raised after caching, and outcomes the guard cannot classify are kept
   as ambiguous.
5. Cancellation before entry gives the canonical cancelled receipt without
   running the runtime; after entry it is cooperative.
6. A rejection raised by the canonical adapter releases the charge only after
   the last caller exits, and only if no accepted, entered or ambiguous
   outcome holds the binding. The snapshot is dropped before the charge and
   the ID are released.

These are scoped invariants of the supported paths, not a rule about
exception types. The canonical adapter can raise a `ValueError` about an
existing record (`RequestConflictError` subclasses `ValueError`), and its
terminal receipt construction validates too. On the supported paths the guard
keeps conflicting payloads from reaching the canonical adapter, valid
execution controls make normal finalization valid, and runtime entry marks
the binding held before anything later can fail. A rejection added between
record insertion and runtime entry, or a broader fault model, would need this
classification revisited.

Inference re-hashes every model, projector and prefix byte when it consumes a
binding. Everything after that check (prefix transfer, projection, casting
and the sampler) runs under completion cleanup that re-hashes them again on
every exit: completion, a budget, cancellation or error exit, a projection
failure, or a `BaseException` such as `KeyboardInterrupt`. The per-call
checks in between compare tensor storage, version counters, frozen flags and
hooks. A failed check ends in an error receipt, never a complete, budget or
cancelled one. An interruption is never replaced or turned into a return: it
propagates unchanged after the canonical adapter caches its error receipt,
with a PEP 678 note (`__notes__`) when the completion check failed.
`UsageReceipt.prompt_tokens` still counts only the submitted text IDs.

## Versioned schemas

Every native object and rule carries a version string. The projector manifest
records all of them, together with the text-batch and schedule versions they
build on.

| Object or rule | Version | Defined in |
|---|---|---|
| `ContinuousPrefixV1` | `prism_u2_continuous_prefix_v1` | `src/backends/u2_native.py` |
| `NativeConfigV1` | `prism_u2_native_config_v1` | `src/backends/u2_native.py` |
| `NativeBatchV1` | `prism_u2_native_batch_v1` | `src/backends/u2_native.py` |
| `NativeLogitsV1` | `prism_u2_native_logits_v1` | `src/backends/u2_native.py` |
| `NativeRequestV1` | `prism_u2_native_request_v1` | `src/backends/u2_native.py` |
| Functional forward | `prism_u2_native_functional_v1` | `src/backends/u2_native.py` |
| Prefix layout | `u2_prefix_before_sample_text_v1` | `src/backends/u2_native.py` |
| Visibility mask | `u2_text_observation_prefix_v1` | `src/backends/u2_native.py` |
| Projector checkpoints | `prism_u2_projector_v1` | `src/modules/projector.py` |

Two profiles exist. `u2_split_v1` admits only the strict-loaded pinned class
`models.internluminau2.modeling_internluminau2.LLaDA2MoeModelLM` under runtime
`strict-local-u2-v1`, in BF16, with the pinned special tokens and split-layout
dimensions. `synthetic` admits source-named CPU toys for tests only.

## Migration

- The native path is additive. No config, registry entry, model class, trainer
  or autoregressive route selects or changes it.
- `ModalityProjector`, its state keys and the autoregressive checkpoints are
  unchanged. `U2ContinuousProjector` is a separate class with its own
  checkpoint family, and nothing converts between the two in either direction.
- Without a prefix, the sampler and adapter match the canonical text runtime
  step for step, so text-only behaviour does not change.
- Projector checkpoints fail closed. The manifest binds the versions above,
  the feature identity, the objective policy, the source map, the U2 and fork
  pins, the model and tokenizer digests and `implementation_digest()`, a hash
  of the full source bytes of `u2_native.py`, `block_diffusion.py` and
  `projector.py`. Changing any of them, including any edit to those three
  files, makes earlier checkpoints refuse to load rather than load under
  different code. A new version means retraining the projector or a separately
  reviewed conversion.
- Optimizer, scheduler, data-cursor and RNG restart are later work.

## Evidence and verification boundary

Focused verification is offline, on synthetic CPU toys:

```sh
python -B -m pytest -q -p no:cacheprovider \
  tests/test_block_diffusion.py tests/test_u2_native_contract.py \
  tests/test_u2_native_gradients.py
```

- [`tests/test_u2_native_contract.py`](../../tests/test_u2_native_contract.py)
  defines the module-form toy: a tiny model with the source's names and
  equations (a dense layer, split-expert layers with grouped top-k routing and
  a shared expert, rotary attention), bound under the `synthetic` profile. It
  is not the pinned model and runs no pinned code. Against it the file checks
  text-only and prefix forward equivalence, router observation, prefix layout,
  masks and length bounds, malformed inputs, non-canonical schedules and turn
  orders, request binding, replay, conflicts, rollback and cancellation,
  storage charged before copies (with copies held at barriers), peak live
  admission scratch under concurrent duplicates at a lowered bound, failed
  snapshots that free their tensors before their charge, rejected snapshots
  that end before their charge and ID (kept exceptions, joined callers and a
  lowered FP64 bound), exact provenance sizing before any text is built (every
  escape width; exactly 64 KiB admitted, one byte more refused), content
  checks in bounded pieces, 16-row snapshot copies into one destination, the
  conservative context bound, chunked prefix digests, frozen-byte re-hashes at
  runtime entry and at every exit (projection failures and interruptions
  included), and multi-layer reachability.
- [`tests/test_u2_native_gradients.py`](../../tests/test_u2_native_gradients.py)
  checks gradients. The functional routed block matches a dense differentiable
  oracle, including the routing-weight derivative. Projector gradients agree
  with central differences away from routing ties, while the source eval
  branch and a detached-routing-weight shortcut both fail that check. A
  text-only batch keeps the projector connected with zero gradients, and the
  projector and router outputs stay FP32 and unchanged under BF16 autocast.
  Frozen flags and bytes stay identical, and projector checkpoints load only
  under their exact manifest.
- [`tests/test_block_diffusion.py`](../../tests/test_block_diffusion.py)
  checks the sampler against the frozen text runtime, call for call.

These tolerances are toy wiring tolerances.

Real-model text parity, gradients through the real frozen U2 model, admitted
scientific features, training, distributed execution and hardware
qualification are separate work, and no evidence for them is recorded here.
Model judgments use the separately accepted parity protocol.
