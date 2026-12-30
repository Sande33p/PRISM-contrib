# Arm training workflow (slice 16b)

`src/training/arm_workflow.py` trains one of the three benchmark arms
(`olmo_pr21_ar`, `u2_native`, `nemotron_diffusion_14b`) from one config, with the same data
order and the same optimizer budget in every arm. `tools/train_arm.py` is its command line.

## What it fixes

- Data order: the S6b schedule plan, built from the training partitions of the frozen split
  manifest and the PR #21 mixture sampler. Held-out partitions cannot enter. The plan digest
  and the manifest digest are checked against the config when it sets them.
- Loss: the S7 reduction. Every component (one per text objective term, plus `alm_edit`,
  `scits_forecast`, `dream_expr`) is a global weighted mean; a counts pass runs before the first
  forward of a window, nothing is divided by the accumulation count, gradients are clipped after
  normalization, inactive gradients are unset, and a globally empty window skips the optimizer
  and the schedule together. Nemotron joint SFT has two components (causal CE and block
  diffusion) with the diffusion coefficient as the component weight; masked alignment has one.
- Optimizer: AdamW, connector group at `lr_connector`, other groups at `learning_rate`, weight
  decay on all, clip 1.0, cosine schedule with warm-up. The matched fields are listed in
  `MATCHED_FIELDS`; `check_matched` refuses arms that differ in any of them.
- Trace: each arm records the IDs its collated batch actually carries (a wrong example shows up as
  `replaced`, a missing one as a skip). A trace snapshot per rank is saved next to every model
  checkpoint. `next_window` is the number of completed windows, so a resume starts at the first
  window not run; a partly run window is replayed whole.
- Resume: arm and backend identity, config digest, plan digest, manifest digest, trainable tensor
  keys and shapes, and the trace (`resume_point`) are verified before any state changes.

## Commands

    python tools/train_arm.py run --dry-run --arm u2_native --windows 4 --ranks 2 \
        --accumulation 2 --output-dir /tmp/arm-run
    python tools/train_arm.py plan --config configs/arm_training_example.yaml
    python tools/train_arm.py verify-trace --plan /tmp/arm-run/schedule_plan.json \
        --checkpoint /tmp/arm-run/checkpoints/step-000004

A dry run uses CPU toy arms (`src/training/arm_toy.py`) and a synthetic manifest; it needs no
weights. A real run needs `adapter` and `provider` (`module:callable`, each taking the config),
the manifest path and its digest. The adapter implements `ArmAdapter`: it collates a
homogeneous microbatch, fixes its corruption plan and counts, and returns component terms
(numerator and count; a batch-mean loss times its count gives the numerator).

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

## Not in this slice

- Adapters wrapping the real Nemotron backend (and structured decoders for the U2 arm).
- Evaluation during training (`eval_every` is part of the matched budget only).
- A multi-process launcher; the engine takes an `all_reduce` for real data parallelism and
  simulates every rank in one process otherwise.
