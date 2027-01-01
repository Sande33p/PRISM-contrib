# U2 production run on Aurora

How to train the frozen U2 diffusion LM through PRISM's own `src/train.py`, data
loaders and Aurora launchers: data prep, environment, a dry-run job, the real
run and resume. Nothing here is run for you; every step that submits work,
copies data or changes shared storage needs an explicit go-ahead (see
[Steps that need approval](#steps-that-need-approval)).

The U2 transformer stays frozen. Only the modality projectors (and optionally
the library encoders) train, under DDP on the trainable modules only.

## What is configured where

| Piece | File |
|---|---|
| Model group (u2_native backend plus the four modalities) | `src/conf/model/u2_native_omnimodal.yaml` |
| Training group (matched budget, `training.u2.*` options) | `src/conf/training/u2_production.yaml` |
| Run config of the Route A trainer (streams, regime, manifest pin) | `configs/u2_production_train.yaml` |
| Text-route mixture preset `u2_text_route_tulu3` | `src/conf/data/omnimodal_u2.yaml` |
| Design `PRISM-U2-PRODUCTION` and its variants | `experiments/prism_designs.yaml` |
| Launcher | `tools/launch_aurora_unified.py --storage u2` (dispatches to `tools/launch_aurora_web.py`; `tools/launch_aurora_daos.py` takes the same flags) |
| Data readiness check (login node, read-only) | `tools/u2_data_readiness.py` |

Variants of the design (each 6 XPU ranks on one node, walltime 06:00:00):

| Variant | Mixture | Use |
|---|---|---|
| `PRISM-U2-PRODUCTION-TEXT-ROUTE` | text_lm, alm_core, scits_qa, kegg_qa | the production run |
| `PRISM-U2-PRODUCTION-TEXT-ROUTE-INTERN-S2` | same, Intern-S2 time-series encoder | needs the intern-s2 venv; pass `model.ts_encoder_id=<id>` on the command line |
| `PRISM-U2-PRODUCTION-SMOKE` | same | 20 steps, save and eval every 10 |
| `PRISM-U2-PRODUCTION-SIX-TASK` | all six tasks plus text | refused at startup: the run config trains the text-route tasks only |

## 1. Data prep

The loaders read six roots, named as in `src/conf/data/omnimodal_u2.yaml`:

| Variable | Layout the loaders expect |
|---|---|
| `PRISM_ALM_ROOT` | `understanding/describe/` (alm_core) and, for alm_edit, `generation/<bucket>/`; each bucket has `manifest.json` (a complete release listing) and `<split>/<shard>.tar` |
| `PRISM_ALM_ORB_CACHE` | `<family>/<bucket>/<split>/<shard stem>/{manifest.json,features.tar}`, built with the pinned OrbV3 checkpoint |
| `PRISM_SCITS_ROOT` | `text/` and `numerical/`, each with `manifest.json`, `shards/` and `val_shards/` |
| `PRISM_KEGG_ROOT` | the Arrow train split; must be `$PRISM_DATA_ROOT/dna_local_shards/kegg` (val and test live in `dna_local_shards_val/kegg` and `dna_local_shards_test/kegg`, each with `state.json`) |
| `PRISM_DREAM_ROOT` | `train.txt`, `val.txt`, `filtered_test_data_with_MAUDE_expression.txt` |
| `PRISM_TULU3_ROOT` | `data/*.parquet` (or `*.parquet` at the root) |

`PRISM_DATA_ROOT` is the root the streamed loaders read. The launcher turns each
variable that is set in the environment (or `.env`) into the matching `data.*`
Hydra override and exports it to every rank.

The U2 backend also needs its asset variables, the `PRISM_U2_*` set: asset
locations plus pinned manifest digests. The authoritative list is `ASSET_ENV`
in `src/backends/u2_options.py`; the tokenizer digest is optional. Assets must
already be in project storage: nothing is downloaded at run time, and the job
sets `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and `HF_DATASETS_OFFLINE`.

Check readiness on the login node (read-only; it lists directories and reads
small JSON files, it does not hash shards, import torch or touch the network):

```bash
python tools/u2_data_readiness.py --scope text-route \
    --split-manifest "$RUN_DIR/split_manifest.json" \
    --split-manifest-digest "$SPLIT_MANIFEST_DIGEST"
# --scope six-task also checks alm_edit, scits_forecast and dream_expr
# --json prints one JSON object; exit 0 ready, 1 not ready, 2 usage error
```

It checks that every root exists and has its layout, that the OrbV3 caches
carry the pinned checkpoint digest, that the `PRISM_U2_*` locations exist and
their pinned digests match the files, and that the locked split manifest loads
with the expected digest and covers the scope's tasks with a ready train
partition. Build that manifest once with `tools/build_split_manifest.py` (see
`docs/diffusion/split-manifest.md`); that is the full content check.

### Tulu 3 text rows for the arm trainer

**Role (decided).** On the U2 runs Tulu 3 (`text_lm`) is a training task, and it is the
language-only part of the mixture: its rows are text with no observation and no features. Both
run configs train on it: regime `joint_6task_tulu3` with `text_route_only` plans the preset
`u2_text_route_tulu3`, text 0.10 (`text_lm`) and 0.30 each for `alm_core`, `scits_qa` and
`kegg_qa`, which is the Tulu share of PR #21's main regime. The split manifest holds `text_lm` as
a training-only task, and the U2 path runs no validation pass (`eval_every` is a matched budget
field that the shared trainer does not act on), so nothing on it reads the Tulu rows the eval
hash keeps out of training (1%).

This differs from the OLMo single-task and two-task runs, where Tulu 3 is not in the training
mixture and is staged only for a periodic text-loss validation. The U2 runs train on it, one
planned microbatch in ten, as the PR #21 reference does.

**What a Tulu row trains: nothing, while the U2 backbone is frozen.** Only the projectors (and
any unfrozen encoder) train, and they act on observation rows only. A Tulu row has none, so no
trainable tensor is in the graph of its loss. U2's v1 forward still builds a graph for it through
a throwaway zero head (`_unused_head` in `src/backends/u2_adapter.py`), so a Tulu microbatch
costs a full U2 forward and backward like any other, and its gradient ends in that unregistered
head. `tests/test_u2_text_lm_role.py` pins this: two runs whose Tulu rows differ in every token
train identical tensors. What Tulu does change:

- All four tasks share one reduction component, `text`, so a Tulu microbatch adds its supervised
  weight to the window's denominator. The modality gradient of that window is scaled by
  `C_mod / (C_mod + C_tulu)`, the supervised weights of its modality and Tulu microbatches. A
  window clipped at `grad_clip` 1.0 loses that scale again; an unclipped one gets less weight in
  AdamW's running averages.
- Its loss is part of the logged `objective` (the log has no per-task loss). With nothing
  trainable on its path, that part does not move in expectation during the run.
- A window whose every microbatch is Tulu would step AdamW on zero gradients (momentum and weight
  decay only). In the production plans (seeds 42, 43 and 44; 5000 windows of 4 microbatches) no
  window is all Tulu, about 10% of the microbatches are Tulu, and 34.5% to 34.7% of the windows
  hold at least one. The combined smoke (seed 42) had 5 Tulu microbatches out of 20 (30 rows),
  one each in windows 0, 3, 4, 6 and 9.

So with a frozen backbone Tulu keeps the U2 schedule matched to the other arms and adds a fixed
text term to the objective, but it cannot teach U2 anything or guard against forgetting: U2's
answer to a language-only prompt cannot change during training. For the same reason the OLMo
runs' periodic Tulu text loss has no U2 counterpart (it would read the same value at every
step). For Tulu to train anything, the run needs a trainable tensor on the text path, and none
exists today.

The `text_lm` task reads the same parquet rows as the autoregressive path, with no new on-disk
format and no per-example IDs. Set, in the `u2_train` options:

```yaml
options:
  text_stream:
    root: <PRISM_TULU3_ROOT>     # optional; defaults to the PRISM_TULU3_ROOT variable
    tasks: [text_lm]             # the only value: this stream serves the text task alone
    eval_fraction: 0.01          # must be the split manifest's (TULU3_EVAL_FRACTION)
    max_chars: 1500              # optional, conservative stand-in for the 768-position cap
    trace_dir: <dir>             # optional; default <output_dir>/stream_trace
```

The stream serves only the manifest's training rows of `text_lm`. It refuses other `tasks`, a
`split` other than `train` and another `eval_fraction` at startup: with another fraction its rows
would differ from the manifest's training rows, and a smaller one, or the `eval` side, would train
on rows the manifest keeps out of training.

`src/data/tulu3_u2_stream.py` subclasses `Tulu3ParquetDataset`: same shard selection, same
rank and worker striding, same eval split, same row order. It yields `{system, user,
answer}` strings (the last assistant turn is the answer, leading system turns are the
system text, earlier turns are folded into the user text as `User:` / `Assistant:` blocks)
and U2's own codec renders and tokenizes them. Rows are skipped when the autoregressive
reader skips them for a reason other than OLMo token count (no or empty assistant turn,
malformed message, crystal marker), and also when no user text is left, a reserved U2
marker appears, or `max_chars` is exceeded. A row within `max_chars` that still compiles over
U2's 768 positions does not stop the run: the trainer takes the next row of the same stream
for that record (see "Position budget" below).

The schedule plan still fixes windows, microbatches, lanes and augmentation seeds; the
content of each planned `text_lm` slot is the next row of that reference rank's stream
(rank = `lane % ranks`). The trace therefore carries the plan's IDs, which say nothing
about content. Per rank, `u2_stream_rank<r>.jsonl` logs window, microbatch, lane, stream
position, epoch, a content fingerprint and a running chain hash, so two arms can be
compared by content. Lost compared with ID lookup: replay by ID and a check that two arms
saw the same IDs. A fresh run starts every stream's file anew, whatever window a task first
appears in (in a multi-task plan most tasks first appear after window 0). A resume at window
W restarts each stream deterministically from its file in the same `trace_dir`: the entries
before W must serve exactly the plan's records of that stream and rank before W, and a missing
file is accepted only when the plan gives that rank no such record. A stream that runs out
starts a new epoch. The other text-route tasks come from `options.native_streams` (below) or
`options.example_loader`.

**Known and decided: ALM core and KEGG train on rows the manifest moved out of train.** The
ALM core and KEGG streams read their native train files, not the manifest's IDs, so they also
serve the training rows that the split manifest moved out of train because they share a group
with a held-out row (correction `parent_overlap_with_heldout`: the same crystal for ALM core,
the same variant for KEGG). In the manifest built for the combined smoke that is 4,550 ALM core
and 460 KEGG training rows. This is deliberate for now: those rows stay in training, so held-out
scores on the overlapping groups are not clean. The SciTS stream reads its train shards the
same way (84 rows moved for `fingerprint_overlap_with_heldout`); that case is not part of this
decision.

### Modality rows (ALM core, SciTS QA, KEGG QA) for the arm trainer

The three modality tasks read their native files the same way, with no new on-disk format and
no per-example IDs. `src/data/modality_u2_streams.py` holds the shared stream (the Tulu 3
stream's per-rank iteration, resume and sidecar logic), the router and the options parser; one
module per task wraps the native reader (`alm_u2_stream.py`, `scits_u2_stream.py`,
`kegg_u2_stream.py`). Rows carry raw `system` / `user` / `answer` text with the modality
markers removed, and the modality input as a raw tensor in `observations` (never 768-wide
features): `UnifiedTransformer.observation_records` then runs PRISM's library encoder and
projector, as for the autoregressive arm. Set it next to or instead of `text_stream`, in the
`u2_train` options (`backend_train` path only; `u2_arm_adapter` carries 768-wide features and
refuses `native_streams`):

```yaml
options:
  native_streams:
    alm_core:
      alm_root: <dir>              # the ALM shard tree
      orb_cache: <dir>             # the matching cached node features
      orb_sha256: <hex>            # optional; default is the pinned Orb checkpoint
      task: describe               # or property (then property_name and subdir are required)
      subdir: understanding/describe/train
      max_atoms: 256               # crystals above this are skipped (the AR path truncates)
      max_chars: 1200
    scits_qa:
      root: <dir>                  # holds <subdir>/ with the .tar shards (or a shards/ dir)
      subdir: text
      max_steps: 128               # default; the most recent 128 steps, one U2 position each
      ts_variates: 10              # = model.ts_variates: pads narrower series with zero channels,
                                   # keeps the first 10 of wider ones; null keeps the stored ones
      max_chars: 1200
      resampled: false             # true draws shards without a fixed seed, so no replay
      partition: shards            # or samples (finite mode): every rank reads all shards
      max_consecutive_skips: 10000 # a rank with no usable row stops with an error
      shuffle_buffer: 32768
    kegg_qa:
      root: <dir>                  # .arrow, else .jsonl / .json files
      dna_tokenizer: <local dir>   # loaded with trust_remote_code, local files only
      max_dna_length: 128          # required; 2 * this must stay under 768
      answer_style: answer_only    # or reasoning_answer (see below: it skips every row)
      max_chars: 1200
      seed: 0
      shuffle_buffer: 10000
    # every task also accepts trace_dir (default <output_dir>/stream_trace)
```

Placement: all observation rows form the turn-0 prefix, which is what U2 admits. For ALM and
SciTS that matches where the autoregressive path puts them (before the user text); KEGG puts
both DNA spans (reference, then variant) first. Skipped rows (over a cap, a reserved U2
marker, malformed, no answer) are counted per reason; the counts are in each fingerprint entry
(`skipped`) and in `stream.skip_counts()`. The caps are heuristics standing in for U2's
768-position limit (see "Position budget" below). SciTS skips no row for its length or channel
count: it keeps only the most recent `max_steps` steps and pads or cuts channels to
`ts_variates`. That is not what PR #21 does for a long series: its Intern-S2-397B encoder
reads up to `ts_max_history` (300,000) steps and pools them into patches, while here every
kept step is one of U2's 768 positions, so `max_steps` (default 128) drops most of a long
series. Each change is counted in `adjusted` (`truncated`, `channels_cut`, `nonfinite`), with
the total of dropped steps as `truncated_steps`; the counts are in each fingerprint entry
(`adjusted`) and in `stream.adjusted_counts()`, so a run shows how much of its series it lost.
A SciTS rank that finds no usable row stops with `ScitsStarvationError` instead of looping.
KEGG reasoning is long: with it, every KEGG row read on Aurora (1,159 rows) was
2,023 to 5,249 characters, so `reasoning_answer` skips them all under the 1,200-character cap
the smokes use (and under 2,000). Both smokes use `answer_only`; check the skip counts.

KEGG answer text differs from the autoregressive target: that target is `<think>...</think>`
then `Answer: <answer>X</answer>`, but U2 refuses those tags inside text (its driver
generates them), so the row is `<reasoning>`, a blank line and `Answer: X`, with no end token.

Fingerprints: per rank and task, `u2_stream_<task>_rank<r>.jsonl` logs window, microbatch,
lane, position, epoch, a hash of the text plus the bytes of every modality tensor, a running
chain hash and the skip count (plus the `adjusted` counters of SciTS and the running
`rejected` counts once a row was replaced). Two arms can be compared by content, not by ID.

Position budget: U2 compiles one example into at most 768 positions, and the observation rows
and the text tokens share them. The observation rows are one per kept SciTS step (at most
`max_steps`), `2 * max_dna_length` for KEGG and the crystal's rows for ALM (at most
`max_atoms`); the text is the rendered prompt plus about twice the answer (U2 lays the answer
out as a noisy copy, padded to its block size, and a clean copy). The character caps only
bound the text roughly. A row whose compiled example is still over 768 positions is not an
error: the adapter rejects it, the trainer takes the next row of the same stream for the same
planned record (its slot, example ID and augmentation seed are unchanged), and the stream
counts it as `rejected` `over_positions`. Both rows keep an entry in the stream's file (the
second one's `replaces` holds the first one's fingerprint), so a resume replays the same rows,
and `stream.skip_counts()` includes the rejections. A microbatch that rejects 64 rows stops
the run: the caps let through rows that do not fit. Rows looked up by example ID have no next
row, so an overlong one stops the run with the compile error.

Lost compared with ID lookup: replay by ID and a check that two arms saw the same IDs. ALM
keeps the native shard order, so its rank streams are rank-ordered and repeatable. SciTS repeats
only with `resampled: false` (webdataset's resampled mode draws shards without a fixed seed),
and then reads the same order for every run seed. KEGG is only seed-reproducible: it repeats
for the same seed, shard layout and worker count. A rank's order is not tied to the plan's
IDs, and resume replays the stream and skips the rows already consumed (the same
`trace_dir` file is required). The SciTS history mean and scale of the autoregressive
transform are not part of a text-route row and are dropped.
A stream that runs out starts a new epoch.

### KEGG-only smoke run

`PRISM-U2-PRODUCTION-KEGG-SMOKE` trains the library DNA projector on KEGG alone, the way
BioReason stage 1 does (frozen backbone, frozen NT-2.5B encoder, KEGG only), but through the
Route A trainer. The stream options live in `configs/u2_kegg_smoke.yaml` (regime
`single_kegg_qa`, 10 windows, accumulation 2, save every 5, six ranks); the design points to
it with `+u2_train.config` and sets `+training.max_dna_length=128` so the DNA encoder's slot
size matches the stream.

Set these in the submitting shell (the launcher forwards them to the job; the config holds
`${...}` placeholders that the stream expands when it opens):

- `PRISM_KEGG_ROOT`: `$PRISM_DATA_ROOT/dna_local_shards/kegg`
- `PRISM_KEGG_DNA_TOKENIZER`: a local directory holding the NT tokenizer files
- the `PRISM_U2_*` asset variables and the pinned split manifest named in the config
  (`manifest_path`, and `manifest_digest`, a placeholder until filled in)

```bash
python tools/launch_aurora_unified.py --storage u2 --design PRISM-U2-PRODUCTION-KEGG-SMOKE \
    --nodes 1 --queue debug --walltime 00:30:00 --project <project> --id u2-kegg-smoke \
    --use-shared-venv --shared-hf-home <shared-hf-home> --cpus-per-task 8 \
    --output-dir <run-dir>/u2-kegg-smoke --batch --dry-run --print-script
```

`max_dna_length` is 128: each span is exactly 128 NT tokens, so the two spans take 256 of the
768 positions and 512 remain for text. DNA longer than that is truncated, not skipped. Rows
are skipped only for text reasons (`max_chars` 1200, a reserved marker, malformed). The smoke
uses `answer_only`: with the reasoning, every KEGG row read on Aurora (1,159 rows) was 2,023 to
5,249 characters, so `reasoning_answer` skipped them all; question plus answer fits 1,200
characters for about 86% of rows. Read the `skipped` count in the
`u2_stream_kegg_qa_rank<r>.jsonl` files after a run (smoke11 skipped about 15 rows against 120
used). BioReason's 1024 per span cannot be used here (2048 > 768). A real submission still
needs the approvals listed at the end of this document.

### Run config for every production design

The Route A trainer needs `+u2_train.config=<yaml>`. The family's `common_overrides` pass
`configs/u2_production_train.yaml` to the text-route, Intern-S2, six-task and smoke designs; the
KEGG and combined smokes override it with their own file. A test composes each design's dry-run
train command and builds its run config, so a design that the trainer would refuse fails there.
`configs/u2_production.yaml` is the `tools/train_arm.py` form of the same budget: `src/train.py`
refuses its `options.device` and `options.backend_options` (the device comes from the launch, the
backend options from `model.backend_options`).

`configs/u2_production_train.yaml` holds the matched budget apart from the run length, regime
`joint_6task_tulu3` with `text_route_only`, the stream options of the combined smoke (the same caps,
SciTS `ts_variates` 10 and `resampled: false`, and KEGG `answer_only`; a test keeps the two files
equal) and the manifest placeholder that refuses to start. It sets no seed.

The Hydra settings of the run and the run config meet in one rule
(`HYDRA_FIELDS` in `src/training/backend_train.py`): a field the run config leaves out takes the
Hydra value, and a field it sets must agree with it, or the run is refused at startup with every
disagreement listed. Neither side wins silently.

| Run-config field | Hydra key |
|---|---|
| `seed` | `system.seed` (always the run seed; a different value in the run config is refused) |
| `windows`, `accumulation`, `per_rank_batch` | `training.max_steps`, `training.gradient_accumulation_steps`, `training.batch_size` |
| `learning_rate`, `lr_connector`, `weight_decay`, `scheduler_type`, `warmup_steps` | the `training.*` key of the same name |
| `save_every`, `eval_every` | `training.save_every_n_steps`, `training.eval_every_n_steps` |
| `sample_every` | `data.sample_every` |
| `grad_clip`, `dry_run`, `manifest_path`, `manifest_digest`, `plan_digest` | the `training.u2.*` key of the same name |
| `options.text_route_only` | `training.u2.text_route_only` |

So the benchmark seeds are `system.seed=42`, `43` and `44`; `--max-steps N` (the launcher's
`training.max_steps=N`) sets the window count; the smoke design's 20 steps and save and eval every
10 take effect; and `training.u2.grad_clip` (1.0) is the clip, which the run config may repeat. The
smoke run configs set accumulation 2 and warm-up 2, so the KEGG and combined smoke designs set
`training.gradient_accumulation_steps=2` and `training.warmup_steps=2` too. `training.u2.plan`,
`trace_dir` and `example_store.*` have no counterpart on this path and must stay null;
`training.u2.resume_verify` must stay true. The design's `data.mixture_preset` (of
`data.mixture_config`) must give the same task and bucket weights as the plan's mixture: the
regime, restricted to the text-route tasks when `text_route_only` is set. The six-task design is
refused at startup, as its `training.u2.text_route_only=false` disagrees with the run config. Every
production design sets `+training.max_dna_length=128`, the KEGG stream's span length, so the DNA
encoder's slot size matches it.

### Combined smoke run

`PRISM-U2-PRODUCTION-COMBINED-SMOKE` (1 node, six ranks, 30 minutes, 10 steps, save 5, eval
10) runs the four text-route tasks of the preset `u2_text_route_tulu3` together: `text_lm`
(Tulu text), `alm_core` (with the Orb cache), `scits_qa` and `kegg_qa`. Its stream options are
in `configs/u2_combined_smoke.yaml`, with small caps, `max_dna_length` 128 and KEGG
`answer_only` (as in the KEGG-only smoke: with `reasoning_answer` every KEGG row is over
`max_chars` 1200 and the stream skips them all). Besides the
`PRISM_U2_*` variables it reads `PRISM_TULU3_ROOT`, `PRISM_ALM_ROOT`, `PRISM_ALM_ORB_CACHE`,
`PRISM_SCITS_ROOT`, `PRISM_KEGG_ROOT` and `PRISM_KEGG_DNA_TOKENIZER` from the job environment
(the ALM and SciTS streams expand `${VAR}` in their paths like the KEGG stream does). The
manifest digest in the config is a placeholder until the frozen split manifest is pinned.

### Where a run writes, and what to watch

`src/train.py` writes the arm outputs under the run's output directory (`hydra.run.dir`, which
the launcher sets to `--output-dir`), not under the job's working directory:
`run_manifest.json`, `schedule_plan.json`, `train_log.jsonl`, `perf.jsonl`,
`checkpoints/step-NNNNNN/` and `stream_trace/`. A relative `output_dir` in the run config is
placed under that directory; an absolute one is used as is. A stream resume reads
`stream_trace/` from the same place, so resubmit with the same `--output-dir`. Every rank
writes to rank 0's directory: the launchers pin `hydra.run.dir` for every design (U2 included),
and a run started without that pin, where each rank's Hydra would make its own time-stamped
directory, still keeps one directory (ranks whose own one differs log a warning).

Each window of `train_log.jsonl` carries `objective`, `grad_norm` (the total norm before
clipping, of the cross-rank mean gradient of that objective), `clip_coef` (the factor clipping
applied), `grad_norm_post_clip` and `clipped`; its `perf.jsonl` event repeats them, with the
objective as `loss`. With `grad_clip` 1.0, a `clip_coef` far below 1 on every window means
each update direction is normalized; AdamW then sets the step size from the learning rate.
`lr` is the rate of each optimizer group that the window's update used, read before the schedule
moves on (with warm-up, the first window's rate is 0).

A window whose pre-clip gradient norm is not finite (the loss itself is checked when the terms are
built) is never applied: it takes no optimizer and no schedule step, and the log shows `stepped`
false, `grad_norm` null, `nonfinite_grad` (the norm as text, `nan` or `inf`) and
`nonfinite_streak` (such windows in a row). Every rank skips the same windows. The run-config field
`max_nonfinite_windows` (default 1, not a matched field and not in the config digest) is the streak
that stops the run with `NonFiniteGradientError`, after that window is logged and before any
further checkpoint: by default the first one stops it, as PRISM's Zone A trainer stops on a NaN
loss. To skip isolated windows, resume from the last checkpoint with
`+u2_train.max_nonfinite_windows=3` (for example); the streak is saved with each checkpoint.

## 2. Environment

Build the shared venv once, on Aurora, from the checked-in lockfile:

```bash
VENV_PATH=<project-storage>/prism-envs/py3.12 bash tools/build_aurora_env.sh
```

The script runs `module load frameworks/2025.3.1` itself (override with
`FRAMEWORKS_MODULE`), creates the venv with `--system-site-packages` and
refuses to overwrite an existing path without `--rebuild`. Interactive shells
that run the script's steps by hand should wrap the module load in `set +u` /
`set -u`: Lmod aborts under `nounset`. The generated job script checks that
`mpiexec` is on `PATH` after its module loads and stops with exit 127 if not.

Which transformers each part needs (the two variants cannot share a venv):

| Venv | transformers | Serves |
|---|---|---|
| default (no flag) | 4.57.6 (the module's) | U2 text tokenizer and preflight, linear time-series projector, SigLIP, the DNA encoder |
| `--intern-s2` overlay | 5.2.0 (with its coupled huggingface-hub 1.32.0 and hf_xet 1.6.0) | the `intern_s2` and `intern_s2_397b` time-series encoders; breaks vLLM's declared range, so build it on a second `VENV_PATH` |

The production variant uses the default venv. Use the overlay venv only for
`PRISM-U2-PRODUCTION-TEXT-ROUTE-INTERN-S2`. The U2 text tokenizer needs
transformers, torch and safetensors; the launcher requires `--use-shared-venv`
for U2 (the packed-tarball path is not supported), with `VENV_PATH` set in `.env`
or the environment.

### Optional per-rank settings

Two opt-in variables change the environment of every rank of a U2 run; leave them unset
to keep the defaults. Like every `PRISM_U2_*` variable they are exported into the job
(from the shell or `.env`, refused if a value holds a shell character), and each rank
applies them right after the launcher's shared Hugging Face cache exports. The web and
DAOS launchers both do this; runs of other backends get no such lines.

| Variable | Effect in each rank |
|---|---|
| `PRISM_U2_HF_HUB_CACHE` | sets `HF_HUB_CACHE` and `TRANSFORMERS_CACHE` (transformers 4.x reads `TRANSFORMERS_CACHE` first) to that hub cache |
| `PRISM_U2_PYTHONPATH` | goes in front of `PYTHONPATH` (once, unless it is already first) for a package overlay on top of the shared venv: at job level, then in each rank after the venv activation and before its webdataset check, and again after the cache exports |

A U2 run never pip-installs into its shared venv. Where the web launcher installs a missing
webdataset for other runs, every rank of a U2 run checks that webdataset imports (from the venv
or the overlay) and stops with an error naming the rank otherwise. The DAOS launcher installs
nothing; its dependency check runs after the overlay. Scripts of other backends are unchanged.

Without `PRISM_U2_HF_HUB_CACHE`, every rank sets `TRANSFORMERS_CACHE` and `HF_HUB_CACHE`,
whatever the job exported before: to `--shared-hf-home` (or `SHARED_HF_HOME` from `.env`)
in the web launcher that `--storage u2` uses, so pointing that flag at the cache works too,
and to the node-local `/tmp/huggingface/hub` in the DAOS launcher. The offline flags stay
set, so the cache is only read.

## 3. Dry-run job

A dry run writes the PBS script under `jobs/` and prints the plan. It never
calls `qsub`.

```bash
export VENV_PATH=<project-storage>/prism-envs/py3.12
# plus the PRISM_*_ROOT and PRISM_U2_* variables above
python tools/launch_aurora_unified.py --storage u2 \
    --nodes 1 --queue <queue> --project <project> --id u2-prod-001 \
    --use-shared-venv --shared-hf-home <shared-hf-home> \
    --cpus-per-task 8 --output-dir <run-dir>/u2-prod-001 \
    --batch --dry-run --print-script
```

`--storage u2` picks the design `PRISM-U2-PRODUCTION-TEXT-ROUTE` unless you pass
`--design`. The run config's reference topology is six ranks (`ranks: 6`, part of the matched
budget), and the trainer refuses a job with another rank count, so a production run uses one
node. With 6 ranks per node and 8 CPUs per rank (`--cpus-per-task 8`; the
default of 16 would not fit 6 ranks on a node) the output has this shape:

1. A `WARNING: U2 asset variables not set: ...` line for each unset `PRISM_U2_*`
   variable (an error, exit 1, when not a dry run).
2. A line `U2 run: N variables forwarded, offline flags set, DDP, 6 ranks per node`.
3. `--- Job script ---` and the full PBS script: modules, the `PRISM_U2_*` and
   `PRISM_*_ROOT` exports, the offline flags, `DIST_STRATEGY="ddp"`, the pre-run
   checks and the per-rank environment (`ZE_AFFINITY_MASK=$LOCAL_RANK`, so each
   rank sees its tile as `xpu:0`).
4. `--- mpiexec line ---`: `mpiexec $HOSTFILE_ARG -n <6 x nodes> -ppn 6 --cpu-bind depth --depth 8 bash -lc '...'`.
5. `--- train command (run by every rank) ---`: `python src/train.py
   model=u2_native_omnimodal training=u2_production data.mixture_config=... data.mixture_preset=u2_text_route_tulu3
   data.sample_every=microbatch training.max_steps=5000 training.u2.text_route_only=True system.seed=42
   +u2_train.config=configs/u2_production_train.yaml +training.max_dna_length=128
   data.<root>=... training.device=xpu exp.id=... hydra.run.dir=<run-dir>/u2-prod-001`.

For seeds 43 and 44 add `system.seed=43` (or `44`) to the launcher command; it replaces the
design's value. Fill in the manifest pin before a real run, in the run config or with
`+u2_train.manifest_path=<file> +u2_train.manifest_digest=<sha256>` on the launcher command.

Read the plan, then check it against section 1 before any real submission. Use
`--tile-stride 2` to give each rank every second tile (default 1: tiles 0 to 5).

## 4. Real run and resume

A real run is the same command without `--dry-run`, after approval. The script
is written to `jobs/` and submitted with `qsub`; logs go under `logs/<design>/`.

To resume, add a checkpoint directory of the run:

```bash
python tools/launch_aurora_unified.py --storage u2 ...same flags... \
    --resume-from-checkpoint <run-dir>/u2-prod-001/checkpoints/step-000500
```

The launcher passes it on as `training.resume_from_checkpoint=<path>`, and the U2 path resumes
from it (an inline `+u2_train.resume=<path>` works the same way; the two may not point at different
directories). Before any state changes the trainer checks the arm and backend identity, the config
digest, the plan and manifest digests, the trainable tensors and every rank's trace snapshot
against the plan. It then restores the trainable state, the optimizer, the schedule, the
stepped-window count and the non-finite streak, and continues at the first window not yet run (a
partly run window is replayed whole). Keep the same `--output-dir`, node count, seed and data
roots: the streams resume from `stream_trace/` in that directory. `--resume-weights-only`
(`training.resume_weights_only`) is refused on this path, and `training.u2.resume_verify` must stay
true.

## Steps that need approval

Each of these needs the user's explicit go-ahead; none is done by the launcher
in dry-run mode:

- `qsub` of any real or smoke job, and the node-hours it spends.
- Staging or uploading data, assets or checkpoints to Aurora project storage.
- Building or rebuilding a venv on Aurora (`build_aurora_env.sh`).
- Building the split manifest on Aurora, if it reads the full data.
- Changing files in a shared Aurora tree (including restoring or moving test
  directories there).
- `git push`, opening or merging a pull request.
- Starting a six-task run (the trainer refuses it at startup until the structured
  decoders train) or an Intern-S2 run (second venv).

## Open points

- The production run config uses the combined smoke's stream options, whose caps are small so
  that most rows fit U2's 768 positions (a row that does not is replaced by the next row of its
  stream). Revisit them (both files together) from the smoke's skip and `rejected` counts and the
  SciTS `adjusted` counts.
- The Intern-S2 variant uses the same run config, so its SciTS rows also carry 10 channels
  (`ts_variates` 10), while the model group's comment asks for `ts_variates: null` with that
  encoder (PR #21 passes it the stored channels). It needs its own run config before it runs.
- The rows and features store of the `tools/train_arm.py` path (`options.example_store`) has no
  builder in the repository yet; the `training.u2.example_store.*` keys are not read and must
  stay null.
- With `model.freeze_encoders=false` the library encoders train at `learning_rate`, the shared
  trainer's rate for every group but the connector, not at `training.lr_vit` as the model
  group's comment says. No production design unfreezes them.
- `--tile-stride` is untested on Aurora; the default of 1 matches every other
  launcher.
