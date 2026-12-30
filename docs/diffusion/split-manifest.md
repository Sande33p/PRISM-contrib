# Locked split manifest

The split manifest fixes, once per pinned PR #21 release, which examples each
task trains on, validates on and is finally scored on. Every later stage (replay,
benchmark planning, scoring and reports) reads its splits from the manifest and
never from a loader's iterator.

- `src/data/split_manifest.py`: the schema, digests, disjointness and
  training-only checks, and the public summary. Standard library only.
- `src/data/split_resolvers.py`: one resolver per task. Each one maps the
  release files and the PR #21 loader behaviour to partitions and records.
- `tools/build_split_manifest.py`: the builder command.

## What the manifest holds

A manifest names the `release` and the `sources` (one content digest per data
release that was read). For each of the seven tasks (`alm_core`, `alm_edit`,
`scits_qa`, `scits_forecast`, `kegg_qa`, `dream_expr`, `text_lm`) it holds:

- a `TaskEntry` with one `Partition` per role (`train`, `validation`,
  `final_eval`, `harness_only`) and the upstream split it comes from;
- a `ValidationPolicy`: `official_split`, `fixed_final_checkpoint` (no
  validation partition) or a seeded training-only `carve_out`;
- one `SplitRecord` per example. A record carries an opaque `example_id`, its
  parent group (`parent_id`, used as the bootstrap cluster and for leak checks),
  `bucket`, `shard_key` and `row_key` (where the loader finds the row), digests
  of the prompt and target, the rendering and preprocessing versions, optional
  structure fingerprints and an optional time window;
- `Exclusion` rows for training rows that the trainer drops, with a reason
  code and, where it applies, the held-out row they collide with;
- explicit `Correction` rows. The reference view keeps every record and the
  corrected view leaves out corrected ones;
- `StatisticCheck` rows that bind each fitted statistic to the IDs it was fitted
  on.

A partition that cannot be resolved is kept with a `Blocker` (a reason code
and a short detail). It is never left empty and never skipped. Asking a BLOCKED
partition for IDs raises `SplitBlockedError`.

The file is canonical JSON. `digest` covers the whole manifest. `split_digest`
covers only the split assignment, so a statistic check can bind to it without
a cycle. `load_manifest(path, expected_digest=...)` verifies the schema, the
canonical form and the digest. `write_manifest` refuses to replace a manifest
whose content differs (`ManifestOverwriteError`).

## Building it

Run the builder where the release data lives (Aurora), with the roots as
environment variables or flags:

```
PRISM_ALM_ROOT=<alm-release> PRISM_ALM_ORB_CACHE=<orb-cache> \
PRISM_SCITS_ROOT=<scits-release> PRISM_KEGG_ROOT=<kegg-release> \
PRISM_DREAM_ROOT=<dream-release> PRISM_TULU3_ROOT=<tulu3-release> \
PRISM_DATA_ROOT=<data-root> \
python tools/build_split_manifest.py --release pr21@<commit> \
    --out <run-dir>/split_manifest.json --summary <run-dir>/split_summary.json
```

`--tasks` builds a subset. `--carve-out TASK=SEED:FRACTION` adds a seeded
training-only validation split. `--corrections` applies explicit corrections.
`--fail-on-overlap` exits 3 when the corrected view still has a cross-role
overlap. A task whose root is not set is recorded as BLOCKED. The summary
holds only opaque IDs, digests, sizes and reason codes: no row text and no
paths.

## How each task is resolved

- `alm_core`: the `understanding/describe` subset. Each shard is paired with
  its OrbV3 cache directory exactly as the trainer pairs it. The trainer drops
  a training shard that has no completed cache, so its rows become
  exclusions. A split with no pair at all, or with an invalid cache, is
  BLOCKED. A held-out shard without a cache keeps its rows, with no cache key.
- `alm_edit`: the seven weighted generation buckets. Training rows follow the
  trainer's filter order. A row is excluded by held-out row ID, then by target
  structure fingerprint, then as a duplicate row ID, then for an invalid
  target. Rows with no source structure are kept.
- `scits_qa` and `scits_forecast`: resolved on their own from `text/` and
  `numerical/`. Training is the set of shards the resampled stream draws from.
  Final evaluation is the finite, exhaustive list of every sample in the listed
  `val` shards. The stream must read exactly the listed training shards.
- `kegg_qa`: the staged `train`, `val` and `test` splits under
  `PRISM_DATA_ROOT`, each checked against its `state.json`. Training is what
  the stream reads, so it is BLOCKED when `PRISM_KEGG_ROOT` is not that
  directory or the stream would read WebDataset shards.
- `dream_expr`: the official `train`, `val` and `test` files. A missing, empty
  or unreadable file blocks its partition. The pinned target standardization
  (mean and population standard deviation) is refitted on the training rows
  only and compared with the pinned values.
- `text_lm`: training only. Rows that the loader's hash sends to its eval
  fraction, and rows its encoder rejects, are recorded as exclusions.

## Using it

```python
from src.data.split_manifest import load_manifest, check_disjointness, public_view

manifest = load_manifest("<run-dir>/split_manifest.json", expected_digest="<digest>")
ids = manifest.final_eval_ids("scits_qa")       # sorted, finite; raises if BLOCKED
train = manifest.records_for("kegg_qa", "train")  # corrected view by default
group = manifest.group_of(ids[0])               # bootstrap cluster
```

`check_disjointness` reports shared parents, shared fingerprints and
intersecting time windows across roles and across tasks. It reports them and
never fixes them. `assert_training_only(manifest, task, ids)` refuses a fitted
statistic that used any non-training row.

## Limits

The resolvers read the release layout and restate the loader rules. Tests use
synthetic fixtures only. The real releases, OrbV3 caches and ASE-backed checks
are Aurora qualifications. Rows that the Tulu 3 trainer skips for length depend
on the tokenizer and are not modelled.
