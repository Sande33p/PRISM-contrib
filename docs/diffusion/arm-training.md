# Arm training workflow (slice 16b)

The shared [Zone A trainer](../../src/training/trainer_zone_a_new.py) trains one of the three benchmark arms
(`olmo_pr21_ar`, `u2_native`, `nemotron_diffusion_14b`) from one config, with the same data
order and the same optimizer budget in every arm. `tools/train_arm.py` is its command line.
`src.training.arm_workflow` still exports `ArmAdapter` and `ArmTrainer` as aliases for
`ModelAdapter` and `ModelTrainer`; `run()` and existing checkpoints remain supported.
The regular AR `ZoneATrainer` is unchanged.

## What it fixes

- Data order: the S6b schedule plan, built from the training partitions of the frozen split
  manifest and the PR #21 mixture sampler. Held-out partitions cannot enter. The plan digest
  and the manifest digest are checked against the config when it sets them. Every plan this
  loop builds, for all three arms (its `olmo_pr21_ar` arm included), samples the arm mixture,
  `src/conf/data/omnimodal_u2.yaml` (`ARM_MIXTURE_PATH`): PR #21's mixture at 392444b, with
  ALM Core as one task. PR #21 split ALM Core into five buckets at 5dd4ee9, in
  `src/conf/data/omnimodal_mixture.yaml`. The benchmark's OLMo reference run trains on those
  five buckets through PR #21's own launcher (`applications/omnimodal/launch_omnimodal.py`),
  and the benchmark plan (`src/benchmark/plan.py`) reads that file too; the arm plans keep the
  unbucketed ALM Core until the arms adopt the buckets.
- Loss: the S7 reduction. Every component (one per text objective term, plus `alm_edit`,
  `scits_forecast`, `dream_expr`) is a global weighted mean; a counts pass runs before the first
  forward of a window, nothing is divided by the accumulation count, gradients are clipped after
  normalization, inactive gradients are unset, and a globally empty window skips the optimizer
  and the schedule together. Nemotron joint SFT has two components (causal CE and block
  diffusion) with the diffusion coefficient as the component weight; masked alignment has one.
- Optimizer: AdamW, connector group at `lr_connector`, other groups at `learning_rate` unless the
  adapter gives a group a rate of its own (`group_learning_rates()`, today only the opt-in U2
  `backbone_lora` group; never the connector), weight decay on all, clip 1.0, cosine schedule
  with warm-up. The matched fields are listed in
  `MATCHED_FIELDS`; `check_matched` refuses arms that differ in any of them.
- Trace: each arm records the IDs its collated batch actually carries (a wrong example shows up as
  `replaced`, a missing one as a skip). A trace snapshot per rank is saved next to every model
  checkpoint. `next_window` is the number of completed windows, so a resume starts at the first
  window not run; a partly run window is replayed whole.
- Resume: arm and backend identity, config digest, plan digest, manifest digest, trainable tensor
  keys and shapes, and the trace (`resume_point`) are verified before any state changes.
- Logging: only the writer emits `train_log.jsonl` and Zone A `perf.jsonl` events
  (`event=train_window`). Each event uses the completed window as its step. The objective
  uses the summed numerators and effective weights across all ranks, not a mean of rank losses.
  A window that steps also logs its gradient: `grad_norm` (total norm before clipping, of the
  cross-rank mean gradient of that objective), `clip_coef` (the factor clipping applied,
  `min(1, grad_clip / (grad_norm + 1e-6))`), `grad_norm_post_clip` (the norm the optimizer
  received) and `clipped`. They are None for a window that does not step. `lr` is the rate each
  group's update used (read before the schedule moves on). An adapter may report values of its
  own for each window: `window_counts()` (nonnegative integers, summed over the ranks) and
  `window_metrics()` (read after the update), logged under `adapter` and in `perf.jsonl` as
  `adapter/<key>`; today only the opt-in U2 backbone adapters do (`lora_adapted_calls`,
  `lora_b_norm`), and an adapter that reports nothing logs as before.
- Non-finite gradients: a window whose pre-clip norm is not finite takes no optimizer and no
  schedule step (its gradients are dropped) and logs `nonfinite_grad` (`nan`, `inf`) and
  `nonfinite_streak`; the flag is reduced across ranks, so every rank skips the same windows.
  `max_nonfinite_windows` consecutive such windows (default 1) stop the run with
  `NonFiniteGradientError` after the window is logged. The streak is saved with each checkpoint
  and restored on resume. It is not a matched field and not in the config digest. A non-finite
  loss is refused earlier, when its component term is built.

## Commands

    python tools/train_arm.py run --dry-run --arm u2_native --windows 4 --ranks 2 \
        --accumulation 2 --output-dir /tmp/arm-run
    python tools/train_arm.py run --accelerate --dry-run --arm olmo_pr21_ar \
        --windows 4 --ranks 1 --output-dir /tmp/ar-run
    python tools/train_arm.py plan --config configs/arm_training_example.yaml
    python tools/train_arm.py verify-trace --plan /tmp/arm-run/schedule_plan.json \
        --checkpoint /tmp/arm-run/checkpoints/step-000004

A dry run uses CPU toy arms (`src/training/arm_toy.py`) and a synthetic manifest; it needs no
weights. A real run needs `adapter` and `provider` (`module:callable`, each taking the config),
the manifest path and its digest. The adapter implements `ModelAdapter`: it collates a
homogeneous microbatch, fixes its corruption plan and counts, and returns component terms
(numerator and count; a batch-mean loss times its count gives the numerator).

A provider may also define `begin(start_window, plan)`, which `train()` calls before the first
load (0 for a fresh run, the resume window otherwise; the U2 data streams decide from it whether
to start or replay their files), and `replace(record, reason)`. An adapter that cannot use one
example raises `ExampleRejected` (the U2 adapters do for an example over 768 positions); the
trainer then asks `replace` for another row for the same planned record, and stops when the
provider has none or a microbatch rejects 64 rows.

## Using the trainer

```python
from src.training.trainer_zone_a_new import ModelTrainer, build_plan, load_manifest

manifest = load_manifest(config)
trainer = ModelTrainer(config, adapter, provider, build_plan(config, manifest),
                       manifest_digest=manifest.digest)
result = trainer.train()
```

By default one process simulates all reference ranks. For an initialized PyTorch process
group, pass `distributed=True`. Alternatively, `--accelerate` initializes Hugging Face
Accelerate, or callers can supply an initialized `accelerator=` with their own trackers.
Use unsharded execution, `mixed_precision="no"` and `gradient_accumulation_steps=1`.
Accelerate handles backward, clipping, barriers and tracker logging. The adapter owns
precision and placement, the plan owns accumulation and data assignment, and `GradientSync`
averages only the trainable gradients once per window. Do not also prepare the model or
loader with Accelerate. Multi-process runs require one process per configured rank and
a shared output directory.

## Production U2 arm (slice 16e)

`src/training/u2_arm_adapter.py` trains the `u2_native` arm for real. Config:

    adapter: src.training.u2_arm_adapter:build_adapter
    provider: src.training.u2_arm_adapter:build_provider
    options:
      backend_options: {...}      # the u2_native option mapping with the pinned local assets
      device: xpu:0               # explicit; cpu, cuda:<i> or xpu:<i>
      example_loader: my_pkg.data:make_loader   # factory(config) -> loader(example_id, task)
      projector_seed: 42          # optional; defaults to the run seed
      projector_state: path.pt    # optional state dict (loaded with weights_only)

- The model is the frozen `U2Backend` (M13/M14 path). The trainable group is the admitted
  `U2ContinuousProjector` (768 to 2048), which maps an example's frozen encoder features to
  turn-0 observation rows; it takes the connector learning rate. An example without
  features takes the v1 text path.
- `prepare` compiles each example alone with a generator seeded from the record's
  `augmentation_seed`, so the corruption plan and the counts are fixed before the forward
  and do not depend on batch composition. `forward_terms` returns one `text` term: the
  summed weighted CE (numerator, equal to the batch mean times the count) and the effective
  weight (count).
- The IDs carried into the trace are those of the examples actually compiled, not the plan's.
- Only text-route tasks are handled; structured-decoder records are refused.

## Nemotron adapter

`src/training/nemotron_arm.py` provides `create_arm_adapter` and `create_example_provider`
(set them as `adapter: src.training.nemotron_arm:create_arm_adapter` and
`provider: src.training.nemotron_arm:create_example_provider`). The adapter wraps the
Nemotron backend: joint SFT gives two components (causal CE with weight 1, block diffusion
with weight equal to the diffusion coefficient); masked alignment gives one. Numerators are
loss sums and counts are answer rows (causal) or masked rows (diffusion), so the S7 reduction
divides by the global count. Corruption is redrawn per logical sample and turn from the
example id and augmentation seed, so a batch's draws do not depend on its composition,
order or position. The trace records the ids a batch actually carries.

The backbone is frozen by the backend, so `options.trainable` must list glob patterns of the
parameters to train. Options: `backend_options` (backend options), `trainable`, `device`; the
released code and weights folders come from `PRISM_NEMOTRON_CODE_DIR` and
`PRISM_NEMOTRON_WEIGHTS_DIR`. The provider reads rows (`turns`, optional `observations`)
through `options.row_reader` (a `module:callable`) or a JSONL file at `options.rows_path`,
and serves only frozen-manifest train ids. Text tasks only. Tests need
`PRISM_NEMOTRON_CODE_DIR` and skip without it.

## U2 production run on one device (slice 16g)

`configs/u2_production.yaml` is the production-shaped `u2_native` config: the catalog budget
(5000 windows, accumulation 4, batch 1, six reference ranks, lr 5e-5, connector lr 1e-4),
`device: xpu:0`, and placeholders (relative paths, `REPLACE_WITH_MANIFEST_SHA256`) that make a
run refuse to start until they are filled in. One device simulates the six reference ranks in
turn, so a window is 24 forward/backward passes. `options.text_route_only: true` drops the
structured-decoder tasks from the mixture and renormalizes it (`text_lm`, `alm_core`,
`scits_qa`, `kegg_qa` at 0.10, 0.30, 0.30, 0.30); its plan digest differs from the matched
six-task plan, so it is a U2-only run, not a benchmark cell. Its options (`device`,
`backend_options`, the example store) belong to this command line; a `src/train.py` run uses
`configs/u2_production_train.yaml` instead (see `docs/training/u2_production.md`), which also
leaves `text_lm` out (`options.exclude_tasks: [text_lm]`, a third each for `alm_core`,
`scits_qa` and `kegg_qa`). This command line's `plan` and toy `run --dry-run` accept that
option too, but the real U2 adapter (`u2_arm_adapter.build_adapter`) refuses it.

Example store (`src/training/u2_example_store.py`, `options.example_loader:
src.training.u2_example_store:make_loader`, settings under `options.example_store`):

    <rows_dir>/<task>.jsonl          {"example_id","task","system","user","answer","features"}
    <features_dir>/<task>/<hex>.pt   floating [N, 768] tensor (torch.save), <hex> = ID digits

The loader serves only training IDs of the pinned manifest, and every training ID of every
text-route task must have a row (checked at construction). A missing, duplicated or relabelled
row, a held-out or structured-task ID and a missing or malformed feature file are errors.
Check the store without a model:

    python -m src.training.u2_example_store --config configs/u2_production.yaml [--features]

Environment (the backend's asset locations and pins, one variable per option, read when the
config leaves the option unset): `PRISM_U2_*` as listed in `src/backends/u2_options.py`
(`ASSET_ENV`). Commands, per seed (42, 43, 44):

    python tools/train_arm.py plan --config configs/u2_production.yaml --seed 42 \
        --output-dir runs/u2_native_s42
    python tools/train_arm.py run --config configs/u2_production.yaml --seed 42 \
        --output-dir runs/u2_native_s42
    python tools/train_arm.py run --config configs/u2_production.yaml --seed 42 \
        --output-dir runs/u2_native_s42 --resume runs/u2_native_s42/checkpoints/step-000500

Checkpoints are written every `save_every` windows; a resume verifies the identity, config,
plan and manifest digests and replays a partly run window whole. The projector only learns
from examples that carry features; rows without them take the v1 text path and give the
projector no gradient.

## Not in this slice

- Structured decoders (`alm_edit`, `scits_forecast`, `dream_expr`) in the U2 and Nemotron arms.
- Evaluation during training (`eval_every` is part of the matched budget only).
- Tensor/pipeline parallelism and sharded model or optimizer state.
