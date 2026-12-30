# Replay traces

PR 15 ("Lock data splits and replay the same examples", item 4) asks for one seeded global
schedule per training regime, generated from the reference sampler and fed identically to every
comparison arm, with observed traces checked against it at every checkpoint and restart. A shared
RNG seed is not enough: the plan is the contract. The code is `src/data/replay_trace.py`
(standard library only; importing it loads no torch, transformers or dataset code). Its tests,
`tests/test_replay_trace.py`, use synthetic fixtures only: no real data release has been planned
or replayed yet.

## The plan

`RegimeSpec` names the regime, its seed, its source weights (source keys such as `text_lm` or
`alm_edit/csp`, in the reference's order; they must already sum to 1, nothing is renormalized),
the number of optimizer windows, the accumulation count, the reference topology (ranks and
per-rank batch size) and the source-draw mode (`microbatch` or `step`).

`SchedulePlan` holds one `ScheduleRecord` per planned example slot:

| Field | Meaning |
| --- | --- |
| `order` | global position, contiguous from 0 |
| `window`, `microbatch`, `lane` | optimizer window, microbatch within it, position in the logical microbatch |
| `source`, `bucket` | PR #21 source and bucket (`None` for unbucketed sources) |
| `example_id` | stable string ID from the split manifest |
| `occurrence` | how many times this example appeared earlier in the plan (intentional repetitions stay in) |
| `augmentation_seed` | per-slot seed; arms derive any per-example randomness from it |

A logical microbatch is microbatch *k* of every reference rank, concatenated rank-major. PR #21
has no per-example augmentation, so the plan defines the seed: the first 15 hex digits of the
SHA-256 of the canonical JSON of `["augmentation_seed", name, seed, window, microbatch, lane]`.
Plans, traces and held-out manifests serialize to canonical JSON with a schema tag and a SHA-256
digest, and loading refuses an edited file.

## How far the seam reaches

`build_schedule(regime, streams)` drives the PR #21 `HomogeneousJointLoader` (and through it
`HierarchicalStepSampler`), imported lazily, over per-rank example-ID streams;
`regime_from_preset(mixture_config, preset, ...)` resolves weights with
`resolve_hierarchical_preset(..., expand_buckets=True)`. The seam reuses the reference for the
source draws, both draw modes, accumulation grouping, `max_steps`, re-iteration of an exhausted
source and source tagging. It does not reproduce dataset internals. `streams[source_key][rank]`
must already reflect each source's own order, rank partition, the skip filters and the ALM Edit
eval exclusion. A rank's stream batches like `DataLoader(batch_size=B, drop_last=False)`, and a
wrap repeats the first pass exactly. A source whose passes differ (a reshuffling or resampled
WebDataset stream, such as SciTS) must be given enough IDs that it never wraps.

## Feeding the arms

`PlanFeed(plan, ranks=R, reshard=...)` gives every arm the same logical batches. An arm may
reshard privately (`contiguous_reshard`, `strided_reshard` or its own function), but
`check_reshard_union` refuses any set of per-rank views that does not union back to the logical
batch, with each record exactly once and each rank's view in plan order. `PlanFeed.iter_rank(rank, start_window=k)`
yields one rank's views from window `k`.

## Observed traces, checkpoints and restarts

`TraceRecorder(plan_digest, arm)` records each consumed record (`record`) or each record the arm
could not use (`skip`, with a reason). `checkpoint(next_window)` snapshots the trace with each
model checkpoint, `merge_checkpoints` joins per-rank snapshots, and `TraceRecorder.resume`
starts a new segment. `compare_trace(plan, trace)` checks every planned slot before the
checkpoint's `next_window` and reports `plan`, `restart`, `dropped`, `replaced`, `reordered`,
`duplicated`, `unplanned` and `field` mismatches, naming the window, microbatch, lane and
example IDs. Skipped records are listed separately and are never replaced; `status` is `PASS`
only with no mismatch and no skip. `resume_point(plan, checkpoint)` verifies the trace and
returns the window to resume from.

## Held-out feed and length preflight

`freeze_heldout` builds a `HeldOutManifest` with per-field digests of every record's prompt,
input history, target and inference-time metadata, in order. `FrozenHeldOutFeed` re-verifies on
every read; `inputs()` hides targets. `preflight_lengths(items, budgets)` runs each arm's own
length function over every item, reports every misfit with its ID and per-arm coverage, and
never truncates. `LengthPreflightReport.reduced_subset(reason)` returns a `DiagnosticSubset`;
a feed restricted to it is marked diagnostic and never counts as a held-out result.

## Wiring still needed in the trainers

The trainers are read-only in this wave, so the plan is not yet wired in:

- `src/training/trainer_zone_a.py` builds a fresh `iter(self.train_loader)` after resume with no
  data fast-forward, so a resumed process restarts the schedule at window 0 while the step counter
  and learning rate continue. It must feed from `PlanFeed.iter_rank(rank,
  start_window=resume_point(plan, trace_checkpoint))`.
- The same trainer saves at `step % save_interval == 0` before `step += 1`, so a checkpoint with
  `training_state.json` step *s* holds *s* + 1 updates, and resuming re-runs window *s*. The trace
  checkpoint must store `next_window = s + 1`, and the resumed step must match it.
- `src/training/trainer_native.py` skips data replay on resume when `WEBDATASET_RESAMPLED=1` (the
  default), and its data-timeout retry re-creates the loader iterator. Both perturb the schedule
  silently: both paths must feed from the plan, and a retry must be recorded or refused.
- Each arm records the IDs its collated batch actually carries, and saves a trace checkpoint next
  to every model checkpoint.

## Contracts with neighbouring slices

The split manifest must provide, for every example, its source, bucket, split and content
digests, and for every source and reference rank the ordered ID stream after all filters.
The benchmark harness consumes `SchedulePlan`, `PlanFeed`, `TraceRecorder`, `TraceCheckpoint`,
`merge_checkpoints`, `compare_trace`, `resume_point`, `FrozenHeldOutFeed`, `preflight_lengths` and
`DiagnosticSubset` from `src.data.replay_trace`.
