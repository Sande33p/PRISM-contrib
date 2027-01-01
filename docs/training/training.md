# Training Pipeline

> The standalone `training/train_zone_{a,b,c}.py` scripts have been removed.
> All training now goes through the Hydra-configured `train.py` entry point,
> dispatched by the Aurora launcher.

## Entry points

- **Trainer**: `train.py` (Hydra; selects model/training/data configs)
- **Launcher**: `tools/launch_aurora_daos.py` (Aurora w/ DAOS),
  `tools/launch_aurora_web.py` (Aurora w/ WebDataset staging from Lustre),
  `tools/launch_baremetal.py` (local / single-node dev),
  `tools/launch_perlmutter.py` (Perlmutter)

The U2 production run (frozen u2_native backend, multi-node DDP) is described in
[u2_production.md](u2_production.md).

See [aurora_operations.md](../platforms/aurora_operations.md) for the full launcher
reference and [scaling_study.md](../results/scaling_study.md) for production configs.

## Stage selection

Training stage is selected via Hydra `training=...`:

| Hydra config | Encoders | LLM | Use case |
|---|---|---|---|
| `training=projector_only` | frozen | frozen | encoder alignment: projector warmup against a frozen encoder and backbone |
| `training=zone_a` | frozen | frozen | standard frozen-backbone DDP training |
| `training=encoder_projector` | trainable | frozen | fine-tune the vision encoder |
| `training=molmo_stage1` | trainable | trainable | encoder alignment with weights unfrozen; full E2E with differential LRs |
| `training=bioreason_sft` | frozen | frozen + LoRA | SFT on instruction data (BioReason/KEGG); projector loaded from the alignment stage and frozen |
| `training=bioreason_grpo` | frozen | frozen + LoRA | RL with GRPO (`ZoneDTrainer` in `src/training/trainer_grpo.py`) |

The last two set `freeze_llm: true` with `lora_enabled: true` — the base
backbone is frozen and the LoRA adapters are the only trainable part.

### A note on the stage names

Older documents label these **Zone A / B / C / D**. That vocabulary is retired:
it was ambiguous about what each stage trains, and the labels in circulation
disagreed with the code. The stages are now named for what they do — *encoder
alignment*, *encoder alignment with weights unfrozen*, *SFT*, and *RL*.

The Hydra keys and class names keep their original spelling for compatibility
(`training=zone_a`, `ZoneATrainer`, `ZoneDTrainer`, `trainer_zone_a.py`), so
those still appear verbatim wherever a command or symbol is quoted. Renaming
them is a breaking change and is tracked separately.

DPO is **not** implemented in the PRISM trainer. It is sometimes described as
"Zone C", but Zone C was SFT, which is implemented; DPO was never wired up at
all.

## Example invocations

```bash
# Aurora, DAOS-backed, projector warmup
python tools/launch_aurora_daos.py \
    --id MY-RUN --design PRISM-OLMO3-E2E-PROD \
    --nodes 2 --batch --queue debug-scaling \
    --dataset-groups projector --use-bucketing \
    --no-pil4dfs --fsdp-production-mode

# Local / baremetal dev
python tools/launch_baremetal.py --id local-test
```

CLI override of any Hydra key is supported, e.g.
`training=molmo_stage1 training.batch_size=2 training.max_steps=200`.

See `experiments/prism_designs.yaml` for the full set of named designs.

## Training an adapter-built backend (`model=u2_native`)

`src/train.py` also trains the U2 diffusion backend. With `model=u2_native` the entry point
skips the AR tokenizer, collators and trainers and hands the run to
`src/training/backend_train.py`, which builds `UnifiedTransformer` with the backend on this
rank's device and drives the shared [ModelTrainer](../../src/training/trainer_zone_a_new.py): the S6b schedule
plan from the frozen split manifest, the S7 reduction (counts pass, one backward per
microbatch, clip, clear inactive gradients) and the replay trace. Any other adapter-built
backend (for example `nemotron_diffusion`) is still refused with a precise error.

What trains: the library projectors, the encoders `freeze_encoders` leaves open, and
optionally the U2 continuous projector (`options.u2_projector`). The backbone is frozen, is
never wrapped for data parallelism and has no optimizer. For a separate experiment that is not
matched with the frozen arms, `options.backbone_lora` attaches low-rank adapters to the U2
backbone and trains them as their own optimizer group (the base weights stay frozen); see
[u2_production.md](u2_production.md#lora-experiment-with-tulu-3-separate-not-matched). Data parallelism averages the
gradients of the trainable tensors only (one gradient reduction per window, plus reductions
for supervision counts and logging); rank 0 broadcasts the starting values.

Settings live in a `u2_train` mapping. It is absent from the shipped Hydra files, so pass
keys with `+`. Use the U2 training group, whose budget keys the run config must agree with
(the default `zone_a` group's would be refused):

```bash
USE_NATIVE_DDP=1 mpiexec -n 6 python src/train.py model=u2_native training=u2_production \
    +u2_train.config=path/to/arm_run.yaml \
    +u2_train.output_dir=/shared/run \
    [training.resume_from_checkpoint=/shared/run/checkpoints/step-000500] \
    [+u2_train.until_window=100]
```

For Accelerate instead of native process setup, use `+u2_train.use_accelerate=true`
under `accelerate launch` and leave `USE_NATIVE_DDP` and `USE_NATIVE_FSDP` unset.
The [shared trainer](../diffusion/arm-training.md#using-the-trainer) retains control of
data assignment, weighted accumulation, trainable-only synchronization and replay.

`config` is an arm-workflow YAML or JSON file (regime, windows, accumulation, learning
rates, `manifest_path`, `options.example_loader`, ...); inline `+u2_train.<key>=...` values
override it. The arm is fixed by the backend. The run seed is `system.seed`: the file or an inline
key may repeat it but a different value is refused. `ranks` falls back to the world size when
neither the file nor an inline key sets it. `ranks` is the
plan's reference topology and must equal the world size (six per Aurora node), or the
process must run alone, in which case it simulates the reference ranks in turn on its device.

The Hydra settings the run already has are not ignored. Each run-config field with a Hydra
counterpart (`windows` and `training.max_steps`, `accumulation` and
`training.gradient_accumulation_steps`, the rates, weight decay, schedule, warm-up, save and eval
intervals, `data.sample_every`, and `grad_clip`, `dry_run`, the manifest and plan pins and
`options.text_route_only` against `training.u2.*`; the full list is `HYDRA_FIELDS` in
`src/training/backend_train.py`) takes the Hydra value when the run config leaves it out, and must
agree with it when the run config sets it; a disagreement refuses the run at startup.
`data.mixture_preset` must give the same weights as the plan's mixture (the regime, restricted by
`options.text_route_only` and `options.exclude_tasks`), and the run config's data streams must
match the tasks that mixture draws. A resume comes from
`training.resume_from_checkpoint` (the launchers' `--resume-from-checkpoint`) or
`+u2_train.resume`; `training.resume_weights_only` is refused. See
[u2_production.md](u2_production.md#run-config-for-every-production-design).

The arm outputs go under the run's own output directory (`hydra.run.dir`, which the Aurora
launchers set to `--output-dir`), never under the working directory: with no `output_dir`
they go there directly, a relative `output_dir` is placed under it and an absolute one is
used as is. In a multi-process run rank 0's directory is used by every rank: without a pinned
`hydra.run.dir` each rank's Hydra makes its own time-stamped directory, so the others take rank
0's (and log a warning) rather than splitting one run's files. Checkpoints go to
`<output_dir>/checkpoints/step-NNNNNN` on a shared filesystem:
rank 0 writes `state.pt` and `meta.json`, every rank writes its own `trace_rank<r>.json`, and
a resume verifies the identity, config, plan and manifest digests and every rank's trace.

Examples are looked up by the plan's example ID through `options.example_loader` (a
`module:callable` factory, for example `src.training.u2_example_store:make_loader`). A row
carries the U2 text fields and optionally `features` (frozen encoder features for the U2
projector) and `observations` (raw image, time-series, crystal or DNA inputs that go through
`UnifiedTransformer.observation_records`). Only text-route tasks are supported; structured
decoders are not part of this path.
