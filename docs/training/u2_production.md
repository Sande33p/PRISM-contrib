# U2 production run on Aurora

How to train the frozen U2 diffusion LM through PRISM's own `src/train.py`, data
loaders and Aurora launchers: data prep, environment, a dry-run job, the real
run and resume. Nothing here is run for you; every step that submits work,
copies data or changes shared storage needs an explicit go-ahead (see
[Steps that need approval](#steps-that-need-approval)).

The U2 transformer stays frozen. Only the modality projectors (and optionally
the library encoders) train, under DDP on the trainable modules only. The runs
train the three modality tasks ALM core, SciTS QA and KEGG QA, a third of the
planned microbatches each; Tulu 3 (`text_lm`) is left out by decision (see
[Tulu 3](#tulu-3-text_lm-left-out-of-the-u2-runs)).

## What is configured where

| Piece | File |
|---|---|
| Model group (u2_native backend plus the four modalities) | `src/conf/model/u2_native_omnimodal.yaml` |
| Training group (matched budget, `training.u2.*` options) | `src/conf/training/u2_production.yaml` |
| Run config of the Route A trainer (streams, regime, excluded tasks, manifest pin) | `configs/u2_production_train.yaml` |
| Mixture preset of the designs, `u2_text_route_no_tulu3` (`u2_text_route_tulu3` is the earlier one, with Tulu 3) | `src/conf/data/omnimodal_u2.yaml` |
| Design `PRISM-U2-PRODUCTION` and its variants | `experiments/prism_designs.yaml` |
| Separate LoRA experiment (Tulu 3 back, adapters on U2's backbone; not matched) | `configs/u2_lora_combined_smoke.yaml`, design `PRISM-U2-LORA-COMBINED-SMOKE`, `src/backends/u2_lora.py` |
| Export of that experiment's adapters to PRISM's torchtune LoRA format | `tools/export_u2_lora.py`, `src/backends/u2_lora_export.py` |
| Launcher | `tools/launch_aurora_unified.py --storage u2` (dispatches to `tools/launch_aurora_web.py`; `tools/launch_aurora_daos.py` takes the same flags) |
| Data readiness check (login node, read-only) | `tools/u2_data_readiness.py` |

Variants of the design (each 6 XPU ranks on one node, walltime 06:00:00; that fits the smoke and
one segment of a production run, whose 5,000 windows run as a chain of two jobs, see
[Real run and resume](#4-real-run-and-resume)):

| Variant | Mixture | Use |
|---|---|---|
| `PRISM-U2-PRODUCTION-TEXT-ROUTE` | alm_core, scits_qa, kegg_qa, a third each (no Tulu 3) | the production run |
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
`docs/diffusion/split-manifest.md`); that is the full content check. The
`text-route` scope still lists `text_lm`, so it also checks `PRISM_TULU3_ROOT`,
which the U2 runs no longer read; the manifest built for `text_lm`, `alm_core`,
`scits_qa` and `kegg_qa` serves them as it is (the plan reads only the tasks it
draws).

### Tulu 3 (`text_lm`): left out of the U2 runs

**Decided: the U2 runs do not train on Tulu 3.** Every U2 run config (the combined smoke,
`configs/u2_production_train.yaml` and its Intern-S2 variant) sets `options.exclude_tasks:
[text_lm]` next to `text_route_only` and configures no Tulu 3 stream. Regime `joint_6task_tulu3`,
restricted to the text-route tasks and without `text_lm`, then plans `alm_core`, `scits_qa` and
`kegg_qa`, a third each: the preset `u2_text_route_no_tulu3`, which the designs set as
`data.mixture_preset` and the trainer compares with the plan at startup. The option is part of the
config digest and of `run_manifest.json`, so a run records what it left out, and a checkpoint of a
run that kept Tulu 3 cannot be resumed by one that excludes it. `exclude_tasks` may list only
`text_lm` (the scored tasks are what the arms are compared on), needs `text_route_only`, and must
list a task the regime draws, so a misspelt task is refused rather than ignored.

**Why: with the U2 backbone frozen, a Tulu row trains nothing.** Its rows are language only: no
observation and no features. Only the projectors (and any unfrozen encoder) train, and they act on
observation rows only, so no trainable tensor is in the graph of a Tulu row's loss. U2's v1 forward
still builds a graph for it through a throwaway zero head (`_unused_head` in
`src/backends/u2_adapter.py`), so a Tulu microbatch costs a full U2 forward and backward like any
other, and its gradient ends in that unregistered head. `tests/test_u2_text_lm_role.py` pins this:
two runs whose Tulu rows differ in every token train identical tensors. What Tulu did change, in
the plans that kept it:

- All text-route tasks share one reduction component, `text`, so a Tulu microbatch added its
  supervised weight to the window's denominator: the modality gradient of that window was scaled by
  `C_mod / (C_mod + C_tulu)`, the supervised weights of its modality and Tulu microbatches. The
  Tulu rows diluted the modality gradient. A window clipped at `grad_clip` 1.0 loses that scale
  again; an unclipped one gets less weight in AdamW's running averages.
- Its loss was part of the logged `objective` (the log has no per-task loss); with nothing
  trainable on its path, that part could not move in expectation.
- A window whose every microbatch is Tulu would step AdamW on zero gradients (momentum and weight
  decay only). In the production plans with Tulu (seeds 42, 43 and 44; 5000 windows of 4
  microbatches) no window was all Tulu, about 10% of the microbatches were Tulu, and 34.5% to 34.7%
  of the windows held at least one. The first combined smoke (seed 42) had 5 Tulu microbatches out
  of 20 (30 rows), one each in windows 0, 3, 4, 6 and 9.

So with a frozen backbone Tulu cannot teach U2 anything or guard against forgetting (U2's answer to
a language-only prompt cannot change during training), while it costs about a tenth of the compute
and dilutes the modality gradient. For the same reason the OLMo runs' periodic Tulu text loss has
no U2 counterpart (it would read the same value at every step). Tulu is worth training only once a
run has a trainable tensor on the text path. The production runs have none; the separate LoRA
experiment ([below](#lora-experiment-with-tulu-3-separate-not-matched)) adds one and keeps Tulu.

**The U2 schedule now differs from the OLMo arm's.** PR #21's main regime `joint_6task_tulu3`,
which the OLMo arm's plan samples, draws Tulu 3 in one microbatch in ten (0.10) and each modality in
three (0.30; 0.15 per task over the six tasks). U2's plan already kept only the three text-route
modality tasks, 0.30 each, because the structured-decoder tasks are not trained on this path; Tulu's
0.10 now goes to those three tasks as well, a third each, so each is drawn about 11% more often than
with Tulu (1/3 against 0.30). The matched budget (windows, accumulation, batch, ranks, rates) is
unchanged, but the two plans have different digests and draw different tasks at a given schedule
position: compare the arms per task, not position by position. The OLMo single-task and two-task
runs are unchanged: Tulu 3 is not in their training mixture and is staged only for a periodic
text-loss validation. In none of these comparisons is `alm_core` like-for-like until the arms adopt
PR #21's ALM Core buckets: U2 keeps PR #21's 392444b ALM Core, one task read from
`understanding/describe` (`src/conf/data/omnimodal_u2.yaml`), while the OLMo arm at 5dd4ee9 draws
ALM Core from five buckets (describe 0.40, property_apps 0.40, arxiv 0.14, camel 0.04, mascqa 0.02).

#### The Tulu 3 stream, for a run that trains a text path

A run that trains `text_lm` reads it through `options.text_stream`: the same parquet rows as the
autoregressive path, with no new on-disk format and no per-example IDs. No production U2 run config
sets it (the separate LoRA experiment's does), and a run that excludes `text_lm` refuses a
`text_stream` block at startup, before the manifest and the model load, instead of ignoring it: the
stream would open and check the Tulu 3 files for rows no record asks for. Its options, in the
`u2_train` options:

```yaml
options:
  text_stream:
    root: <PRISM_TULU3_ROOT>     # optional; defaults to the PRISM_TULU3_ROOT variable
    tasks: [text_lm]             # the only value: this stream serves the text task alone
    eval_fraction: 0.01          # must be the split manifest's (TULU3_EVAL_FRACTION)
    max_chars: 1500              # optional, conservative stand-in for the 768-position cap
    trace_dir: <dir>             # optional; default <output_dir>/stream_trace
```

The stream serves only the manifest's training rows of `text_lm`: the split manifest holds
`text_lm` as a training-only task, and the U2 path runs no validation pass (`eval_every` is a
matched budget field that the shared trainer does not act on), so nothing on it reads the Tulu rows
the eval hash keeps out of training (1%). The stream refuses other `tasks`, a `split` other than
`train` and another `eval_fraction` when it is built, with the run's provider (after the manifest,
the plan and the model load), not at startup: with another fraction its rows would differ from the
manifest's training rows, and a smaller one, or the `eval` side, would train on rows the manifest
keeps out of training. Its root is checked earlier: when the plan draws `text_lm` from the stream,
the run resolves `root` (else `PRISM_TULU3_ROOT`) at startup and refuses to start, before the
manifest and the model load, when neither is set, the root is not a directory, or it holds no
`data/*.parquet` or `*.parquet` files (searched as the reader searches them; nothing is read).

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
      max_steps: 128               # default; rows per series, one U2 position each
      pooling: mean                # default null: the most recent max_steps steps, one row each;
                                   # mean or max: max_history steps pooled into max_steps rows
      max_history: 300000          # read only with pooling (default PR #21's ts_max_history)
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
count, and every row it yields takes one of U2's 768 positions. The run configs pool (`pooling:
mean`): the stream keeps the most recent `max_history` steps (300,000, PR #21's
`ts_max_history`, the history its Intern-S2-397B encoder reads) and averages a longer series into
exactly `max_steps` (128) rows in time order, while a series of at most 128 steps keeps one row
per step. Without pooling (the stream's default) it keeps only the most recent `max_steps` steps,
which drops most of a long series (see "SciTS series" below). Channels are padded or cut to
`ts_variates`. Each change is counted in `adjusted` (`truncated`, `channels_cut`, `nonfinite`,
`pooled`), with the steps the history cap drops as `truncated_steps` (with pooling only those
beyond `max_history`) and the kept steps of the pooled series as `pooled_steps`; the counts are
in each fingerprint entry (`adjusted`) and in `stream.adjusted_counts()`, so a run shows how much
of its series it lost or summarized.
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
and the text tokens share them. The observation rows are at most `max_steps` per SciTS series
(one per pooled row, or per kept step without pooling), `2 * max_dna_length` for KEGG and the
crystal's rows for ALM (at most `max_atoms`); the text is the rendered prompt plus about twice
the answer (U2 lays the answer out as a noisy copy, padded to its block size, and a clean copy).
The character caps only bound the text roughly. A row whose compiled example is still over 768
positions is not an error: the adapter rejects it, the trainer takes the next row of the same
stream for the same planned record (its slot, example ID and augmentation seed are unchanged),
and the stream counts it as `rejected` `over_positions`. Both rows keep an entry in the stream's
file (the second one's `replaces` holds the first one's fingerprint), so a resume replays the
same rows, and `stream.skip_counts()` includes the rejections. A resume checks that chain: a
replacement comes right after the row it replaces, in its slot, and the running `rejected` counts
grow by one there and nowhere else. As the two rows share a slot, a lost last replacement is
caught by the stream cursors saved with the checkpoint (see
[Real run and resume](#4-real-run-and-resume)). A microbatch that rejects 64 rows
stops the run: the caps let through rows that do not fit. Rows looked up by example ID have no
next row, so an overlong one stops the run with the compile error. The streams serve lane L from
the rank stream `L % ranks`, which is the rank that trains the lane only with one lane per rank,
so a run with `text_stream` or `native_streams` and `per_rank_batch` other than 1 is refused at
startup. With `per_rank_batch` 2 on six ranks, lanes 0 and 6 share rank stream 0 but train on
ranks 0 and 3, so two processes would read the same rows and write one stream file; with more
lanes per rank than ranks, one rank would hold two lanes of one rank stream and could not
replace the earlier row.

Lost compared with ID lookup: replay by ID and a check that two arms saw the same IDs. ALM
keeps the native shard order, so its rank streams are rank-ordered and repeatable. SciTS repeats
only with `resampled: false` (webdataset's resampled mode draws shards without a fixed seed),
and then reads the same order for every run seed. KEGG is only seed-reproducible: it repeats
for the same seed, shard layout and worker count. A rank's order is not tied to the plan's
IDs, and resume replays the stream and skips the rows already consumed (the same
`trace_dir` file is required). The SciTS history mean and scale of the autoregressive
transform are not part of a text-route row and are dropped.
A stream that runs out starts a new epoch.

**Known and decided: ALM core, KEGG and SciTS QA train on rows the manifest moved out of
train.** The ALM core and KEGG streams read their native train files, not the manifest's IDs, so
they also serve the training rows that the split manifest moved out of train because they share a
group with a held-out row (correction `parent_overlap_with_heldout`: the same crystal for ALM core,
the same variant for KEGG). In the manifest built for the combined smoke that is 4,550 ALM core
and 460 KEGG training rows. This is deliberate for now: those rows stay in training, so held-out
scores on the overlapping groups are not clean. The SciTS stream reads its train shards the
same way (84 series moved for `fingerprint_overlap_with_heldout`, byte-identical to held-out
series), and the same decision keeps them in training, as for the KEGG and ALM rows, so held-out
SciTS scores on those series are not clean either.

### SciTS series: pooled rows or Intern-S2 features

Without pooling (the stream's default) the SciTS stream keeps only the most recent `max_steps`
(128) steps of a series, one U2 position each. Of the 28,515 train series read on Aurora, 28.9%
have at most 128 steps and are seen whole. The median series has at most about 6,000 steps, so it
keeps at least about 2% of them; common lengths are 1,000, 5,000, 6,000 and 220,500 steps (128 is
under 0.1% of the last), and the longest series has 11.1 million. The first combined smoke, which
did not pool, dropped about 98,000 steps per SciTS row. PR #21's OLMo arm instead runs the frozen
Intern-S2-397B time-series encoder over the most recent 300,000 steps (`ts_max_history`) and
gets 249 rows per series: `tokens_per_instance` is measured at `max_ts_length` 512 with 10
variates, and `_pad_intern_s2_tokens` pools a longer output to 249 rows with
`adaptive_avg_pool1d` and pads a shorter one. Three ways to close the gap:

| Option | What U2 gets | Needs | Same features as PR #21 |
|---|---|---|---|
| (c) pooled rows, `pooling: mean` | the whole kept history (up to 300,000 steps) pooled into at most `max_steps` rows, through the linear encoder | nothing more: in the tree, and set in the smoke and production run configs | no: a linear encoder over pooled values |
| (a) Intern-S2 inside the U2 venv | Intern-S2 features computed in the run | a compatibility layer for transformers 4.57.6 (below) and a parity check against the 5.2 venv on Aurora | only if that check passes |
| (b) precomputed Intern-S2 features | PR #21's frozen encoder output, read per row like the ALM Orb cache | one feature job in the 5.2 venv, about 50 to 65 GB of project storage, a cached-feature encoder and stream option (not written yet) | yes, apart from PR #21's training-time dropout (below) |

For a fair U2-versus-OLMo comparison (b) is the one to use: both arms then read the same frozen
encoder output and differ only in the backbone and the trained projector. (c) is the interim
that needs no job, and the decided setting of the runs until (b) exists. It lets U2 see the whole
history, but through a weaker encoder than OLMo's, so a SciTS gap between the arms would mix
encoder and backbone effects. (a) is not recommended (see below).

#### Pooled rows (set in the smoke and production run configs)

```yaml
    scits_qa:
      max_steps: 128          # rows per series, one U2 position each
      pooling: mean           # null (default): the most recent max_steps steps; mean or max: pool
      max_history: 300000     # read only with pooling: the most recent steps kept (PR #21's value)
```

With `pooling: mean` (or `max`) the history cap keeps the most recent `max_history` steps
(default 300,000, PR #21's `ts_max_history`), and a series with more steps than `max_steps` is
pooled into exactly `max_steps` rows with the adaptive pooling bins PR #21 uses for its rows
(`pool_series` in `src/data/scits_u2_stream.py`; `mean` averages in float64). Row `i` covers
steps `floor(i * T / max_steps)` up to `ceil((i + 1) * T / max_steps)`, so the rows span the whole
kept history in time order. A series of at most `max_steps` steps keeps one row per step, as
without pooling. Channels, non-finite values, skips and the position budget are unchanged (still
at most `max_steps` rows). `mean` is the PR #21 analogue; `max` keeps short spikes that `mean`
dilutes. The `adjusted` counters gain `pooled` (series pooled) and `pooled_steps` (the kept steps
those series summarize; `pooled_steps / (pooled * max_steps)` is the mean number of steps per
row), and `truncated_steps` then counts only the steps beyond `max_history`. Pooling is
deterministic, so replay and fingerprints hold. `max_history` without `pooling` is refused.

The stream's default stays `pooling: null`. Both `configs/u2_combined_smoke.yaml` and
`configs/u2_production_train.yaml` set `pooling: mean` and `max_history: 300000` in
`native_streams.scits_qa` (a test keeps their stream options equal, and another reads pooled rows
through them). The Intern-S2 run config does not pool: its encoder pools the stored series itself.
`max_steps` stays 128; 249 would match PR #21's row count and leave 519 positions for the text.
The combined smoke that passed on Aurora ran without pooling (and with Tulu 3), so the next
combined smoke is the first to run pooled rows: read its `adjusted` (`pooled`, `pooled_steps`) and
`rejected` counts.

#### Intern-S2 inside the U2 venv: what fails

The vendored `src/encoders/intern_s2_preview_397b` files are transformers 5.2 code. Under the U2
venv's 4.57.6 (checked locally with 4.57.3; the local 5.0.0 fails too):

- import: the configuration module needs `configuration_utils.PreTrainedConfig` and
  `modeling_rope_utils.RopeParameters`; the modeling module needs `transformers.initialization`,
  `conversion_mapping.register_checkpoint_conversion_mapping`,
  `core_model_loading.{Concatenate,MergeModulelist,WeightConverter}`,
  `integrations.{use_experts_implementation,use_kernelized_func}`,
  `masking_utils.create_bidirectional_mask`, `utils.torch_compilable_check`,
  `utils.generic.{is_flash_attention_requested,maybe_autocast,merge_with_config_defaults}` and
  `utils.output_capturing.{OutputRecorder,capture_outputs}`. Past those, 4.57's `auto_docstring`
  fails on the PEP 604 annotations of the (unused) language-model classes;
- run: the time-series path (the encoder's attention and the Q-former's BERT layers) calls
  `ALL_ATTENTION_FUNCTIONS.get_interface` and passes `inputs_embeds=` to the two mask builders,
  which 4.57 (and 5.0) do not have.

The 397B language model is never built: `_load_intern_s2_model` builds only the time-series model
(about 148 million parameters) from its own config and checkpoint. A throwaway stand-in layer for
all of the above, kept out of the tree, made that model build and run under 4.57.3 on CPU with
random weights, so a shim is possible. It is not small or clean: it puts stand-ins into
transformers' own modules (13 entries, plus `auto_docstring` during the import) and re-implements
5.2's attention dispatch and mask builders, whose exact behaviour decides whether the features
equal PR #21's. Only a run against the 5.2 venv on Aurora can check that, and once such a run is
needed, (b) gives PR #21's features exactly.

#### Precomputed Intern-S2 features: plan (nothing written or run yet)

1. Feature tool, run in the 5.2 venv (the `--intern-s2` overlay): for each SciTS QA shard
   (`text/shards/` and `text/val_shards/`), decode every sample with PR #21's transform
   (`ModalityAwareWebDatasetWrapper.sample_transform` with the `prism_olmo_1b_omnimodal` model
   config: the most recent 300,000 steps, the stored channels), run
   `TimeSeriesEncoder(encoder_type="intern_s2_397b", num_vars=10, max_ts_length=512,
   load_pretrained=True)` on PR #21's staged checkpoint (`model.ts_encoder_id`) in eval mode, in
   bf16 under bf16 autocast as PR #21's trainer runs it, and write the unpadded rows of its output
   (at most 249 by 4096, bf16) per sample to one safetensors file per shard, keyed by the sha256
   of the decoded float32 series (shape and bytes). Each shard also gets a small JSON index (key,
   steps, channels, rows); a top-level `manifest.json` holds the checkpoint sha256, the
   transformers and torch versions, the PRISM commit, the dtype, `max_history`,
   `tokens_per_instance` (249) and every shard file's digest. Ranks take shards `[rank::ranks]`
   and never overwrite a finished shard.
2. U2 side: a `native_streams.scits_qa.feature_cache` option (with the expected checkpoint
   sha256) that yields the cached rows instead of the series and refuses a row with no entry, and
   a cached time-series encoder type that returns them as they are (width 4096, Intern-S2's
   `out_hidden_size`), so PRISM's projector maps 4096 to 2048 as it does for OLMo. Tests with a
   small synthetic cache.
3. Job size: 31,749 series (28,515 train, 3,234 validation). On a laptop CPU in float32 the
   time-series model took 0.09 to 0.68 s per single-channel series (1,000 to 300,000 steps) and
   5 s for 300,000 steps by 10 channels, so one debug node with six XPU ranks should need well
   under an hour: first a 15-minute run on one shard to time it, then one node for up to 60
   minutes. Storage: at most 249 x 4096 x 2 bytes (about 2 MB) per series, about 65 GB for all
   at the maximum and nearer 50 GB with the short series; storing the 1024-wide output before
   Intern-S2's own small projector instead would take a quarter of that, with that projector and
   the pooling applied in the U2 run. The command each rank would run (tool and flags to be
   written):

   ```bash
   # 5.2 venv, one debug node, six ranks (one XPU tile each); --max-shards 1 for the timing run
   python tools/precompute_scits_ts_features.py --scits-root "$PRISM_SCITS_ROOT/text" \
       --splits shards val_shards --checkpoint <ts_encoder_id> --out <feature-dir> \
       --rank "$RANK" --ranks 6 --device xpu --dtype bf16
   ```
4. Fairness notes: PR #21's trainer puts the whole model in train mode, so the frozen encoder's
   dropout (0.1 in the Q-former and in its channel mixer) perturbs its training features; the
   cache holds the eval-mode features PR #21 evaluates with (caching several dropout draws
   would cost that much more storage). Up to 249 rows per series leave 519 of U2's 768
   positions for the text; SciTS questions and answers are short, and a row that still does not
   fit is replaced and counted (`over_positions`).

Steps that need approval: the two jobs and their node-hours, running in the 5.2 venv, writing
the feature files to project storage, and staging the new tool on Aurora.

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
`configs/u2_production_train.yaml` to the text-route, six-task and smoke designs; the Intern-S2
variant and the KEGG and combined smokes override it with their own file. A test composes each
design's dry-run train command and builds its run config, so a design that the trainer would
refuse fails there.
`configs/u2_production.yaml` is the `tools/train_arm.py` form of the same budget: `src/train.py`
refuses its `options.device` and `options.backend_options` (the device comes from the launch, the
backend options from `model.backend_options`). On that path the real U2 adapter refuses
`exclude_tasks` (its example store needs rows for every text-route task; only the toy `plan`
and `run --dry-run` accept it), so that file still plans `text_lm`.

`configs/u2_production_train.yaml` holds the matched budget apart from the run length, regime
`joint_6task_tulu3` with `text_route_only` and `exclude_tasks: [text_lm]` (no Tulu 3 stream), the
stream options of the combined smoke (the same caps, SciTS pooled rows with `ts_variates` 10 and
`resampled: false`, and KEGG `answer_only`; a test keeps the two files equal) and the manifest
placeholder that refuses to start. It sets no seed.

`configs/u2_production_train_intern_s2.yaml`, the run config of
`PRISM-U2-PRODUCTION-TEXT-ROUTE-INTERN-S2`, is that file with the SciTS input changed, as PR #21
feeds the Intern-S2-397B encoder: no stream pooling (the encoder pools the series itself, so the
production file's `pooling` and `max_history` are left out), `ts_variates: null` (each series keeps
its stored channels; the encoder takes any count, and `model.ts_variates` 10 only sizes its
token-count probe) and `max_steps: 300000` (PR #21's `ts_max_history`, the encoder's own history
cap). A test keeps every other field equal to the production file, so the matched budget and the
mixture (no Tulu 3) are the same. The longer history
costs no extra U2 positions: the encoder's patch stride grows with the series (a 250th of its
length above 500 steps), so it emits about 250 rows for any longer series and about half the
steps for a shorter one, and PRISM keeps at most `min(tokens_per_instance(), max_ts_length)`,
249 with `max_ts_length` 512. That count comes from replaying the encoder's chunk and patch
arithmetic, not from a run; check `tokens_per_instance()` in the intern-s2 venv before the
first run.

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
regime, restricted to the text-route tasks when `text_route_only` is set and without the tasks of
`exclude_tasks` (so the designs set `u2_text_route_no_tulu3`). The six-task design is refused at
startup, as its `training.u2.text_route_only=false` disagrees with the run config. Every
production design sets `+training.max_dna_length=128`, the KEGG stream's span length, so the DNA
encoder's slot size matches it.

The data streams of the run config must match the tasks the plan draws, also checked at startup
(`check_streams` in `src/training/backend_train.py`), before the manifest and the model load. A
stream for a task the plan never draws is refused, not ignored, because it would open and check its
data for rows no record asks for: a `text_stream` block in a run that excludes `text_lm`, or a
`native_streams` entry for a task outside the regime. A task the plan draws with no stream is
refused too unless `options.example_loader` serves it; otherwise the run would stop at that task's
first record.

### Combined smoke run

`PRISM-U2-PRODUCTION-COMBINED-SMOKE` (1 node, six ranks, one hour, 10 steps, save 5, eval
10) runs the three modality tasks of the preset `u2_text_route_no_tulu3` together, a third each:
`alm_core` (with the Orb cache), `scits_qa` (pooled rows) and `kegg_qa`; `text_lm` is excluded
as in the production run. Its stream options are in `configs/u2_combined_smoke.yaml`, with small
caps, `max_dna_length` 128 and KEGG `answer_only` (as in the KEGG-only smoke: with
`reasoning_answer` every KEGG row is over `max_chars` 1200 and the stream skips them all). Besides
the `PRISM_U2_*` variables it reads `PRISM_ALM_ROOT`, `PRISM_ALM_ORB_CACHE`, `PRISM_SCITS_ROOT`,
`PRISM_KEGG_ROOT` and `PRISM_KEGG_DNA_TOKENIZER` from the job environment (the ALM and SciTS
streams expand `${VAR}` in their paths like the KEGG stream does); it reads no Tulu 3 data. The
manifest digest in the config is a placeholder until the frozen split manifest is pinned. The
manifest built on Aurora for the first combined smoke covers `text_lm`, `alm_core`, `scits_qa`
and `kegg_qa`, and it serves this plan as it is: the plan reads the training rows of the tasks it
draws only, and a test builds a plan without `text_lm` from such a four-task manifest. The first
combined smoke on Aurora spent about 19 minutes before its first window (model, manifest and plan
load) and about 15 seconds per window, 22 to 27 minutes in all, so the design asks for one hour
rather than 30 minutes. That smoke also trained `text_lm` and kept 128 raw SciTS steps per row;
the next one is the first to run the current config. Launch it through the design:
`configs/u2_combined_smoke.yaml` with the model group alone is refused at startup, as the default
training group disagrees with its budget (the same holds for `configs/u2_kegg_smoke.yaml`).

### LoRA experiment with Tulu 3 (separate, not matched)

`PRISM-U2-LORA-COMBINED-SMOKE` (1 node, six ranks, one hour, 10 steps, save 5, eval 10,
accumulation 2, warm-up 2) is a separate experiment, not one of the matched arms: it brings Tulu 3
(`text_lm`) back and trains low-rank adapters on U2's own backbone, so that the language-only rows
train something. Its run config, `configs/u2_lora_combined_smoke.yaml`, is the combined smoke's
(same stream options, budget and manifest pin) without `exclude_tasks`, with a `text_stream`
block and with `options.backbone_lora`; the design sets the preset `u2_text_route_tulu3` (text_lm
0.10, alm_core, scits_qa and kegg_qa 0.30 each). The job also needs `PRISM_TULU3_ROOT`, which the
run checks at startup, before the manifest and the model load: it refuses to start when neither
`text_stream.root` nor `PRISM_TULU3_ROOT` is set, or when the root holds no `data/*.parquet` or
`*.parquet` files (as any run whose plan draws `text_lm` from a `text_stream`; see the Tulu 3
stream above). Its plan, its mixture and its trainable set differ from the matched arms', so
compare it with them per task, not as a benchmark cell; a checkpoint of it cannot resume a frozen
run or the reverse (the config digest and the trainable identity differ).

How the adapters work (`src/backends/u2_lora.py`): U2's v1 forward applies each projection as
`F.linear(hidden, module.weight, module.bias)` and checks that the bound model never changes, so
the OLMo runs' module swap (`src/utils/lora_utils.py`) cannot be used. The adapter tensors live
outside the bound model; while the backend runs its own forwards (`training_terms`, `generate`,
`encode_context`), a torch function mode adds `alpha / rank * B(A(x))` to the `F.linear` calls
whose weight is an adapted one. The v1 code runs unchanged, the base weights stay frozen and keep
passing the frozen checks, and a backend with no adapter attached never enters the mode.

Because the adapters act only on the `F.linear` calls the mode sees with the adapted weight itself,
a torch build whose mode misses those calls, or a rebinding of a base weight, would drop them
without an error: the smoke would still run, with zero adapter gradients and `lora_b` at zero. So
the mode counts, per adapted linear, the calls it changes, and every training forward checks the
count: one backbone pass applies each adapted linear once (100 of them in the smoke: 5 in each of
the 20 layers), and a forward in which one got fewer changed calls than passes raises
`U2LoRANotAppliedError`, which lists the targets and linears left out, before its loss is returned,
so before any optimizer step. Entering the mode's block inside itself is refused as well (the
correction would be added twice).

`options.backbone_lora` keys: `rank` (default 32), `alpha` (64), `dropout` (must be 0.0: the
adapters have no dropout path, so another value would record a setting the run does not apply),
`target_modules` (default all of `query_key_value`, `dense`, `gate_proj`, `up_proj`,
`down_proj`: the attention of every layer and the dense and shared-expert MLPs; the routed
experts, the router and `lm_head` are never adapted) and `learning_rate` (default the run's
`learning_rate`, as the OLMo LoRA runs). The smoke uses rank 32, alpha 64, all five
targets and 5e-5: 11,255,808 adapter parameters on U2's 16.9 billion. `lora_a` starts
Kaiming-uniform from `system.seed` and `lora_b` at zero, so the first forward equals the frozen
one. The adapters are the optimizer group `backbone_lora`, are covered by the gradient sync, the
clip and the non-finite guard like the projectors, are saved in each checkpoint's `state.pt` as
`backbone_lora.*` tensors and restored by the verified resume. `run_manifest.json` lists the group
with its parameter count and the rate its optimizer group holds when the file is written, which is
after the scheduler's first factor: with the smoke's warm-up that factor is 0, so the manifest
shows `lr` 0.0 for `backbone_lora` (and for `connector`). That is expected; the configured rate is
`options.backbone_lora.learning_rate` in the manifest's `config` (5e-5), and the rate each window's
update used is in the `lr` list of `train_log.jsonl`, in the order of `trainable_groups` (0.0 in
window 0, 2.5e-5 in window 1, then the cosine decay from 5e-5). Each rank prints its peak device
memory at the end (`u2_backbone_lora_peak_memory`). Estimated on top of the frozen smoke, per
tile: about 0.23 GB for the adapter tensors, their gradients and AdamW state, and about 0.55 GB of
extra activations per microbatch.

Each window of `train_log.jsonl` of a run with adapters also holds `adapter`, with
`lora_adapted_calls` (the `F.linear` calls the adapters changed in the window's training forwards,
summed over the ranks) and `lora_b_norm` (the L2 norm of all `lora_b` tensors together, after the
window's update); `perf.jsonl` repeats them as `adapter/lora_adapted_calls` and
`adapter/lora_b_norm`. A run without adapters logs neither.

Acceptance of the smoke (from its output directory; every item must hold):

- Every window steps: `train_log.jsonl` has 10 windows, each with `stepped` true, and the summary
  line rank 0 prints at the end has `stepped_windows` 10.
- No non-finite gradient: every window has a finite `grad_norm`, `nonfinite_grad` null and
  `nonfinite_streak` 0 (the guard stops the run at the first non-finite window).
- The adapters act in every window: `adapter.lora_adapted_calls` > 0 in each (1,200 in the
  expected plan: 2 microbatches on each of 6 ranks, one backbone pass each, 100 adapted linears),
  and no `U2LoRANotAppliedError` in any rank's log.
- The adapters move: `adapter.lora_b_norm` is above 0 after every window from the first one whose
  `backbone_lora` entry of `lr` is nonzero (window 1); after window 0, whose rate is 0.0, it is
  still 0.0.
- Tulu 3 rows are in the traces: the replay trace snapshots of `checkpoints/step-000010/`
  (`trace_rank<r>.json`, one per rank) together hold the plan's `text_lm` records (30 in the
  expected plan, in 5 microbatches), and `stream_trace/u2_stream_rank<r>.jsonl` holds an entry for
  each Tulu 3 row served (a row replaced for its length adds one).
- `checkpoints/step-000005/` and `checkpoints/step-000010/` exist, and the `trainable` of each
  `state.pt` holds the `backbone_lora.*` tensors (200: `lora_a` and `lora_b` of the 100 adapted
  linears, 11,255,808 values) next to the projectors', with a `backbone_lora` entry in the
  identity of its `meta.json`.

#### Exporting the adapters for PRISM's LoRA tooling

The adapters exist only in a checkpoint's `state.pt`. `tools/export_u2_lora.py` writes them in the
format of `src/utils/lora_utils.py` (`save_lora_adapter`), so the OLMo runs' LoRA tooling can load
them into, or merge them with, a module-calling U2 (the HF modeling code of `LLaDA2MoeModelLM`)
for evaluation:

```bash
python tools/export_u2_lora.py <run-dir>/checkpoints/step-000010 --out <dir>/lora_adapter.pt
```

`lora_adapter.pt` maps `<path>.lora_a.weight` (`[rank, in]`) and `<path>.lora_b.weight`
(`[out, rank]`) to the trained float32 tensors, `<path>` being the linear's path in
`LLaDA2MoeModelLM` (`model.layers.<i>.attention.query_key_value`, `model.layers.0.mlp.gate_proj`,
`model.layers.<i>.mlp.shared_experts.down_proj`, ...; 200 tensors for the smoke). Its sidecar
`lora_adapter.pt.meta.json` holds `rank`, `alpha` and `target_modules` (`load_lora_adapter` checks
the rank when given `expected_rank`, `merge_lora_into_base` checks alpha; neither reads
`target_modules`), and the provenance: dropout, scale, dtype, module paths, the
SHA-256 of the adapter file and of `state.pt`, the checkpoint's recorded identity and the
`u2_lora.py` digest. The settings are read from the run's `run_manifest.json` (two levels above
the step directory) unless `--rank` and `--alpha` are given, and must reproduce the adapter
identity the checkpoint records, which is where alpha is kept: another rank, alpha or target list,
a dropout other than 0 and a checkpoint without `backbone_lora` tensors are refused (a
`u2_lora.py` other than this tree's needs `--lora-code-digest`).

Then use one of two routes, after `src.backends.u2_lora_export.check_fits(model, path,
route="merge")` (or `route="load"`): both tools use only the keys a model has and drop the rest
with a warning, so `check_fits` checks the paths where each tool looks them up, the shapes, that
the modules suit the route and each `LoRALinear`'s alpha / rank. It takes a path for a merge only
from `dict(model.named_modules())`, the merger's own mapping (which lists a module once, so an
alias at a second path is refused), and only at an `nn.Linear`, the one module type the merger
changes; a load needs a `LoRALinear` at a registered submodule path.

- Merge: `u2_lora_export.merge_adapter(model, path)` folds `alpha / rank * B @ A` into the plain
  linears where the model is, on each weight's device and in its dtype, with the sidecar's alpha
  (it runs `check_fits` itself). `merge_lora_into_base(model, path, alpha=meta["alpha"])` gives
  the same weights, bit for bit, for a model on the CPU, but it builds `B @ A` on the CPU, so for
  a model on an XPU or CUDA device it fails with a device mismatch: move the model to the CPU
  first (`model.to("cpu")`) and back afterwards (`model.to(device)`).
- Load: `apply_lora_torchtune(model, rank=..., alpha=..., dropout=0.0, target_modules=...)` with
  the sidecar's values, then `load_lora_adapter(model, path, expected_rank=...)`. Before
  inference, first cast every `LoRALinear` to the model's dtype (`layer.to(dtype=torch.bfloat16)`
  for each `LoRALinear` in `model.modules()`) and then move the wrapped model to its device
  (`model.to(device)`), in that order, so the float32 copies (about 61 GB for the real U2's
  routed experts) never reach the device: `apply_lora_torchtune` builds them on the default device in the default
  dtype (the CPU and float32 unless changed), whatever the linear it replaces was, so without
  that step an XPU, CUDA or bfloat16 model fails at its first `LoRALinear`. It copies the base
  weights into that dtype, which must hold them exactly (float32 does for bfloat16 weights).
  Cast only those layers: `model.to(dtype=...)` also casts the model's float32 tensors, such as
  the rotary `inv_freq` buffer of the LLaDA2-MoE modeling code, which changes its outputs.

On the real U2 the leaf-label selection of `apply_lora_torchtune` also wraps every routed expert
(14,592 more `LoRALinear` layers, about 1.2 billion extra adapter values at rank 32, with `lora_b`
left at zero, and base weights rebuilt in the default dtype), so the merge is the lighter route.
In bfloat16 the routes round differently (U2 adds a float32 low-rank result to a bfloat16 output;
casting the `LoRALinear` layers to bfloat16 rounds the low-rank factors, and a bfloat16 merge
rounds the weight change to the weight's grid, which can absorb much of a short run's change), so
only a float32 or float64 evaluation reproduces the trained outputs to rounding;
`tests/test_u2_lora_export.py` checks that on the toy U2.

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
`nonfinite_streak` (such windows in a row; any other window, an empty one too, resets it). Every
rank skips the same windows. The run-config field `max_nonfinite_windows` (default 1, not a
matched field and not in the config digest) is the streak that stops the run with
`NonFiniteGradientError`, after that window is logged and before any further checkpoint: by
default the first one stops it, as PRISM's Zone A trainer stops on a NaN loss. To skip isolated
windows, resume from the last checkpoint with `+u2_train.max_nonfinite_windows=3` (for example);
the streak is saved with each checkpoint, and a resume whose limit the saved streak already
reaches is refused.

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
   model=u2_native_omnimodal training=u2_production data.mixture_config=... data.mixture_preset=u2_text_route_no_tulu3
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

The 5,000 windows of a production design do not fit its 06:00:00 walltime: a window takes about
25 seconds on one node after about 20 minutes of loading, so the windows alone need about 35
hours. A production run is therefore a chain of two jobs with the same flags and `--output-dir`:

```bash
# J1: windows 0 to 499; the run stops after the checkpoint step-000500
python tools/launch_aurora_unified.py --storage u2 ...same flags... \
    +u2_train.until_window=500 --queue capacity --walltime 06:00:00
# J2: from that checkpoint to window 5,000
python tools/launch_aurora_unified.py --storage u2 ...same flags... \
    --resume-from-checkpoint <run-dir>/u2-prod-001/checkpoints/step-000500 --walltime 52:00:00
```

For a `PRISM-U2-PRODUCTION*` design the launchers print `WARNING: U2 walltime ...` when the
walltime cannot cover the windows the job would run at that rate (from the window of the
checkpoint it resumes from to `u2_train.until_window`, else to `training.max_steps`); the launch
still goes ahead.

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
stepped-window count and the non-finite streak (a streak that already reaches the run's
`max_nonfinite_windows` is refused), and continues at the first window not yet run (a partly run
window is replayed whole). Each rank also restores its random state (CPU, and its XPU), saved
with its data streams' cursors in `state_rank<r>.pt` next to its trace snapshot, so a frozen
encoder that still runs dropout in training mode (Intern-S2's) draws as the uninterrupted run
did. Keep the same `--output-dir`, node count, seed and data roots: the streams resume from
`stream_trace/` in that directory. `--resume-weights-only` (`training.resume_weights_only`) is
refused on this path, and `training.u2.resume_verify` must stay true.

Before its first window a run moves the entries of `train_log.jsonl` and `perf.jsonl` for the
windows it is about to run, which the job that stopped after its last checkpoint wrote (up to the
window that failed), to `train_log.rolled_back.jsonl` and `perf.rolled_back.jsonl`, after a header
line (a fresh run in a directory that already holds logs moves all their window entries). Each
log then holds one entry per window, and the entries of the failed job stay readable.

A checkpoint saved before `state_rank<r>.pt` existed (for example by a chain started on older
code) still resumes as before, with a warning in the log: its random state is not restored and
the streams are not checked against saved cursors.

Before any row is read, each rank checks every stream file the resume needs: one per task and
rank that the plan gives a record before the resume window, also a task with no record after it
(which the run would never read again). Each file must exist, its entries before that window
must come first, at stream positions 1, 2, ... with an unbroken chain hash, and they must serve
exactly the plan's records of that task and rank before the window; a last line cut short by a
crash is dropped. Each replacement must follow the row it replaces, and the kept entries must end
at the stream's cursor in the checkpoint (rows consumed and chain hash), which catches a lost last
entry, such as the replacement of a rejected row, that the plan's slots cannot show. Every process
reads the cursors of all ranks. One error lists every file that fails. The ranks then agree in one
all-reduce, so a refusal on any rank stops them all before the first window instead of leaving the
others waiting in a collective. A stream file is rewritten with its kept entries in one step, so a
crash during the resume leaves the old file or the new one.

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
- Tulu 3 stays out of the production U2 runs, which have nothing trainable on the text path. The
  separate LoRA experiment (`PRISM-U2-LORA-COMBINED-SMOKE`) trains backbone adapters with Tulu 3;
  taking adapters into a production run needs its own decision (matched arms, budget, Tulu).
- `tools/u2_data_readiness.py --scope text-route` still checks the Tulu 3 root, which the
  production U2 runs no longer read (the LoRA smoke does).
- The rows and features store of the `tools/train_arm.py` path (`options.example_store`) has no
  builder in the repository yet; the `training.u2.example_store.*` keys are not read and must
  stay null.
- With `model.freeze_encoders=false` the library encoders train at `learning_rate`, the shared
  trainer's rate for every group but the connector: this path does not read `training.lr_vit`
  (the training group's value is unused), so the encoders have no rate of their own. No
  production design unfreezes them.
- `--tile-stride` is untested on Aurora; the default of 1 matches every other
  launcher.
