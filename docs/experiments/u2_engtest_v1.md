# U2 engineering test v1: projector-only training on one Aurora XPU tile

**Status:** version 4 ran as jobs 9266643 (part 1) and 9266965 (part 2) at commit
40dfcf5, in deterministic mode, and both exited 0. The unchanged continuity check
passed with every difference exactly zero, and the resumed run's checkpoints hold the
same projector, optimizer and RNG bytes as the uninterrupted reference's (see **Results
of v4**). Review fixes made after those jobs are listed in **Changes after review**;
the v4 results remain those of 40dfcf5.

Before that, the two-job layout ran as jobs 9260742 (part 1, exit 0) and 9262160 (part
2, exit 1) with deterministic mode off. Training, the forced stop, the resume in a new
job and the frozen-weight checks all worked. The continuity check failed its
tolerances, but two runs that were never interrupted differ from each other by as much
(see **Results of the two-job run**). That failure measured XPU run-to-run noise, not a
resume fault, which is why version 4 adds deterministic mode and held-out scores (see
**Diagnostics (v4)**).

Earlier jobs: 9258197 was refused at admission before any training (see **U2** below),
and 9258684 trained part-a and the resumed part-b, but its reference reached the
deadline before its first step, which is why the test is two jobs. **Claim:** none.
This is engineering evidence only.

## Purpose

The test checks that the PR4 native path trains on Aurora: forward, backward and
AdamW on `U2ContinuousProjector`, peak XPU memory, atomic checkpoints, and a restart
in a new process that continues the same run.

- The targets are existing AstroPRISM spectrum captions, used only as stand-ins.
- U2 and AION-1 stay frozen; only the projector (Linear 768→2048, FP32) trains.
- `U2NativeAdapter` and its admission path are not used.

The PRI-36 split marks every row `hold`, and its split document does not authorise
training. This run is the projector-only engineering test the user chose. No loss
value from it supports a scientific claim, and it does not change the hold.

## What runs

`tools/u2_engtest/pbs/engtest_debug.pbs` runs the test as two debug jobs, chosen by
`ENGTEST_PART` (two-job layout). Each step is one rank on tile 0
(`ZE_FLAT_DEVICE_HIERARCHY=FLAT`, `ZE_AFFINITY_MASK=0`):

| Job | Step | Environment | Tool | What it does |
|---|---|---|---|---|
| 1 | `extract` | AION (polymathic-aion 0.0.2) | `extract_aion_spectrum_features.py` | Frozen AION-1 Base spectrum features `[416, 273, 768]` FP32, the captions, and a manifest |
| 1 | `extract-heldout` | AION | `extract_aion_spectrum_features.py --split development` | The same for the 100 held-out `development` objects; if it fails, only the held-out scores are lost |
| 1 | `part-a` | U2 parity | `train_projector.py --force-stop-after-step 8 --reference-dir` | Fresh run, forced stop after step 8, then an uninterrupted 0→16 reference in the same process |
| 2 | `part-b` | U2 parity | `train_projector.py --resume` | Copies job 1's run directory and resumes the copy to step 16 in a new process |
| 2 | `check` | U2 parity | `verify_continuity.py` | Compares part-a plus part-b with the reference |

When the held-out features exist, each training process ends by scoring projectors on
them (see **Diagnostics (v4)**).

Job 2 names job 1 by `ENGTEST_RESUME_JOB` and refuses (status 2) before anything runs
unless job 1 was a part-1 job that ended with status 0, at the same commit and with a
byte-identical env file, and left a checkpoint, a reference record and a feature
manifest. Both jobs must also have run on a clean tracked tree, an empty
`git status --porcelain --untracked-files=no`, because only then does the commit name
the code that ran; untracked files are allowed. Job 2 only reads job 1's directory:
the resume runs on a copy that is compared with the original before training. The
resumed process therefore runs in a different PBS job, perhaps on another node.

Each training process verifies the source and asset manifests and strict-loads U2
once, in BF16 on `xpu:0`, through the existing loader, exactly as the parity runner
does. It then builds `U2NativeForward` with `NativeConfigV1(profile="u2_split_v1")`.

Each micro-step does the following:

1. Compile one caption with the existing text/denoise compiler.
2. Attach its 273 feature rows with `prepare_native_batch`.
3. Run `U2NativeForward.forward` and take `native_objective` with the reference policy.
4. Backpropagate into the projector.

Each optimizer step clips gradients to norm 1.0, steps AdamW and checks that the frozen
weights have not changed. A full rehash of the frozen weights ends every run.

## Inputs and pinned identities

The tools refuse to run if any of these do not match.

**Objects.** The 416 `fit` rows of the PRI-36 split manifest:

- Paperclip document `c382cb18-9529-4ad4-9c3d-986ecb8d41eb`, revision `1355cfed-86c7-4651-86fa-00d0e112974c` (number 2).
- Body SHA256 `e197fa2f755f5c9f5295ab26b31935e03f8fe8d3751668d0c7034f4d7f620c8b`.
- 340 groups, all from the original train split.

The split CSV is committed byte for byte as `tools/u2_engtest/pri36_p3_split.csv`
(SHA256 `5310197f47491d68708efe940365a5f3f03797e5ab64f98777c59b77920b7097`). The
extractor also checks the candidate-to-row mapping hash
`f8defba6a387a2ae2a675a5ece2098a44ef314490585962c13f3eb37c54ff712`.

**Data.** AstroPRISM release `77c577500423771a9fddeb22a37ad86624b7fe86`:

- `SHA256SUMS` itself must hash to `36803855c1cf56d64715ee40e7e8a36091c46049d4148de4e0a2cbf7e9b0f50f`.
- The four spectrum arrays (646 × 7781), `metadata/candidates.jsonl` and `data/spectrum_caption/train.parquet` must match both their `SHA256SUMS` entries and the pins in the extractor.
- Caption rows must carry the constants the AstroPRISM prepare tool writes (accepted, reviewed, `training_allowed`, `alignment_training`, train split). The rows must also match the split CSV's IDs and groups.

**Encoder.** AION-1 Base, `polymathic-ai/aion-base` at revision
`40541618104bab0fa85c8af68daeb867a720bb8c`, from PRI-36 encoder manifest document
`423d3b6c-cc62-4eb9-82f9-9358c7e53575`, revision `ab5182cd-8f9f-4594-a92d-a3025e374952`.
Four files are pinned by size and hash:

| File | Pin |
|---|---|
| `model.safetensors` | SHA256 `b89465b7…234b` |
| `config.json` | git blob `6f1f456a…` |
| `codecs/spectrum/model.safetensors` | SHA256 `37734361…3c9b` |
| `codecs/spectrum/config.json` | git blob `cf222587…` |

The spectrum path mirrors the AstroPRISM implementation (935d2ba):

1. Build `DESISpectrum` from FP32 copies of flux, ivar and wavelength plus the boolean mask.
2. `SpectrumCodec.encode` gives 273 tokens.
3. `AION.encode(..., num_encoder_tokens=273)` gives `[273, 768]`.

Every parameter is frozen and the codec runs in FP32. The PRI-36 delivery-validation
document (`0b9d6e19-68ae-4aa4-b91c-12f8b986928f`, revision
`ef42c587-a83e-40a5-8666-7e3e7b979a1f`) is recorded in the feature manifest.

**Feature identity.** The manifest's `feature_identity` holds exactly the five fields
PR4 requires: `modality = spectrum`, plus the encoder and codec revisions and digests.
Each digest is the SHA256 of the canonical file-identity record. Every sample's
`source_digest` hashes the dataset revision, the candidate index and its four spectrum
rows. The projector checkpoint manifest is built by PR4's `projector_manifest` from
this identity.

**U2.** The source root, both source manifests and the asset manifest are the ones
admitted for Phase B, and every manifest is given by SHA256. The checkpoint root is the
directory named `nvidia`.

U2 has two source manifests in different formats, and the parity runner takes them
separately. The source manifest (`source-manifest.json`) is the six-entry preflight
list that `preflight_u2` reads. The imported source manifest is the trust manifest, a
JSON object with a `files` object, that `verify_manifest(kind="source")` checks; Phase B
named it in its run context as `imported_source_manifest`. The first job, 9258197, gave
the preflight list to both checks. It was refused at admission ("expected JSON object")
before any training, so the training command now takes `--imported-source-manifest`
separately and refuses a swapped or unpinned manifest before anything loads.

## Training configuration (fixed before data)

| Setting | Value |
|---|---|
| Optimizer steps | 16 (forced stop after 8) |
| Micro-steps per step | 4, one sample each |
| Learning rate | AdamW 1e-4, betas (0.9, 0.999), eps 1e-8, no weight decay |
| Gradient clip | norm 1.0 |
| Seed and block size | seed 0, block size 32 |
| Objective policy | `reference` |
| `--min-admitted` | 64, the number of samples one 16-step run draws |

The global policy, `prism_global_weighted_masked_ce_v1`, is refused with more than one
micro-step per step: accumulating micro-steps would average their means instead of
taking its one weighted mean.

The sample order is a seeded SHA256 permutation of the admitted samples for each
epoch. The compile seed of each micro-step is also a SHA256 function of the seed and
the micro-step index. The initial projector comes from the seed on the CPU generator
inside a forked RNG, which seeds no other generator and leaves the CPU one as it was.
None of the numbers depends on global RNG state, so a resumed run recomputes exactly
the schedule an uninterrupted run would.

Captions are never truncated. A sample is excluded, and the reason recorded in
`data-plan.json`, in these cases:

- its caption contains a reserved U2 marker or tokens outside the plain-text domain;
- its text rows exceed the position limit;
- its text rows plus 273 feature rows exceed `min(768, model positions)`.

## Checkpoints, resume and stopping

Checkpoint files:

- `checkpoints/state-stepNNNNNN.pt` holds PR4's `save_projector_checkpoint` payload, the AdamW state, the step, the data cursor, every RNG state, the identity context and the run identities. The context covers the train, native-config, data-plan, feature-manifest and projector-manifest digests, the caption codec identity and the full `U2NativeForward.binding`. The run identities are the U2 provenance and manifest digests, the checkpoint and tokenizer identities and the runtime record.
- A sidecar `.pt.json` records the file's SHA256 and size. `latest.json` points to the newest checkpoint, and only a checkpoint it names is committed.
- Every file is written to a temporary name, fsynced and renamed. Checkpoints are never overwritten.
- A process stopped between writing a checkpoint and updating `latest.json` leaves files of a later step behind. A resume moves them to `checkpoints/uncommitted/`, under a numbered name if one is taken, so that step can be saved again, and lists them in its run record under `set_aside_checkpoints`. Nothing is deleted, and a link or any other non-regular file there refuses the resume.
- Every training process also saves a checkpoint at the forced-stop step (`--checkpoint-every 8`), so the reference keeps its step-8 state beside part-a's. The continuity check does not read the setting.

Resume reads the checkpoint with `weights_only=True`. It refuses any difference in the
context, step or cursor, and any difference in the run identities beyond the PBS job id
and the device `uuid=`, so a resume cannot change the software, the device model or
the deterministic switches. It also refuses a checkpoint without a complete optimizer
and RNG state (the same structural checks as the continuity check, below). It then
restores the projector, the optimizer and every RNG state. Run directories, step logs
and run records are exclusive, so a label cannot be reused.

Each process stops cleanly when the next step would cross the deadline (its job's start
plus 58 minutes, less a 300 s margin). The margin is for the final checkpoint and the
full frozen-weight rehash. A deadline stop exits with 3 and leaves a resumable
checkpoint. Exit codes are 0 for done, 2 for refused and 1 for failed. The reference
starts only after the main run finished as requested (completed, or the requested
forced stop).

Each training process prints the wall seconds of every start-up and training phase to
stderr as an `engtest-phase` line when the phase ends, and in `phase_s` on its status
line. The phases are the imports, admission checks, features, the model load and its
parts (source manifest, device, asset manifest, preflight, checkpoint,
`U2NativeForward`, codec), and each training run. With held-out scores they also
include `heldout.features`, `heldout.plan` and one `heldout.<run|reference>-<step>` per
score. They change nothing that runs.

## Continuity check

The check compares part-a plus part-b with the uninterrupted reference. It writes
schema `prism_u2_engtest_continuity_v3`. The protocol (16 steps of 4 micro-steps,
forced stop after step 8) is pinned on its command line and never read from the
evidence. The report also gives each run's PBS job number (never the server name)
under `jobs`, and `layout`: `two-job` when part-b ran in another job than part-a,
`one-job` when it did not.

The check trusts nothing it reads:

- Every run record and step-log line is parsed strictly. `NaN`, `Infinity` and
  out-of-range numbers are rejected.
- Every record is validated for schema, fields and types before any comparison.
  Each runtime identity must hold exactly its fields (Python, platform, package
  versions, device, device identity, the four deterministic switches and the PBS job
  id), each well formed.
- Each checkpoint must hold one AdamW parameter group over the projector's two
  tensors, each tensor's state at the checkpoint's step with finite moments of its
  shape, and well-formed Python, NumPy, torch CPU and device RNG states.
- Malformed, non-finite or incomplete evidence is a listed failure, never a skip. The
  same defect in all three runs fails; it is not a match.

These must match exactly:

- the statuses, the step ranges and the pinned protocol;
- the link from part-b back to part-a's final checkpoint, by its full checkpoint
  record;
- every identity digest, the codec identity, the binding and every run identity.
  Each must be present in all three runs, and a field missing from all three
  fails. Part-a and the reference share one process, so all their run identities
  must match. Part-b may differ from part-a only in the two runtime fields that
  name one job or one physical device: the PBS job id, and the `uuid=` inside the
  device properties. Its device model, driver, package versions, Python, platform
  and every other identity must match;
- step coverage: 1..8 in part-a, 9..16 in part-b and 1..16 in the reference;
- a complete record of exactly 4 micro-steps per step, numbered in order, each
  with a finite loss;
- the full micro-step schedule: sample, compile seed and batch digest;
- each final checkpoint's bytes, its binding to its run record and a finite FP32
  projector.

These must agree within tolerances fixed now, because the U2 oracle was not bitwise
repeatable on XPU in Phase B:

| Quantity | Tolerance |
|---|---|
| Per-micro-step loss | rtol 0.02 plus atol 1e-3 |
| Final projector distance, relative to the reference weights | ≤ 0.01 |
| Final projector distance, relative to the reference's movement from its initial weights | ≤ 0.1 |

The movement-relative measure catches a lost optimizer state or a restart from initial
weights even when the weights barely move. Every distance and ratio must be finite.
A reference projector with zero norm, or one that never moved from its initial
weights, fails; there is no floor on either denominator. The check also reports
bitwise flags for the losses, the projector and the optimizer state. On CPU the
synthetic tests require bitwise equality.

A pass needs no failure and all four checks to have run on valid evidence: records,
step logs, checkpoints and projector. The report lists them under `checks`.

The first version of this check (schema `prism_u2_engtest_continuity_v1`) let
non-finite values, incomplete step records and fields missing from every run pass,
and it did not compare the codec identity or the run identities. A job that ran it, such as
the first engineering-test job, is recomputed with the current check on its retained
outputs. The in-job v1 verdict is not reported. Schema v2 required all three runs to
share every run identity, including the PBS job id, which the two-job layout cannot
meet; v3 is v2 with the part-b exception above and the `jobs` and `layout` fields.

## Results of the two-job run

Jobs 9260742 and 9262160 ran at commit 732c8d4, in BF16 on one tile, with torch's
deterministic mode off (its default). They used 0.57 and 0.39 node-hours. The check
failed only its tolerances:

| Quantity | Result | Tolerance |
|---|---|---|
| Micro-step losses outside tolerance | 16 of 64 (6 before the resume, 10 after) | none |
| Final projector distance, relative to the reference weights | 1.264% | ≤ 1% |
| Final projector distance, relative to the reference's movement | 46.8% | ≤ 10% |

Runs that were never interrupted disagree by as much:

- Part-a and the reference shared one process, the same features and the same
  schedule (samples, compile seeds and batch digests). Their losses already differ at
  step 1, before any update, by 0.70%, 4.66%, 0.87% and 1.81% for the four
  micro-steps. Over steps 1–8 the median difference is 1.07%; 6 of 32 are outside the
  loss tolerance and none is bitwise equal. The forward pass itself does not repeat.
- Part-a of job 9258684 (an earlier commit with the same training code and schedule,
  and its own feature extraction) and part-a of job 9260742 differ at step 8 by 0.90%
  of the weights and 47.5% of the movement. That is the size of the resumed run's
  1.264% and 46.8% at step 16. Every run moved the same distance from the initial
  projector: 0.50 at step 8 and 0.70–0.71 at step 16.

The tolerances therefore sit below the platform's own run-to-run spread, and no resume
can meet them. Probable causes, not yet tested: the U2 forward sends each token to its
top-k experts, so small BF16 differences can change which experts run; the backward of
the expert dispatch adds gradients through an indexed scatter whose order is not fixed;
and AdamW's first updates have nearly the same size whatever the gradient's size, so a
weight whose gradient is near zero still moves a full step, in a direction that noise
can reverse. That inflates the movement-relative distance most.

## Diagnostics (v4): deterministic mode and held-out scores

Version 4 changes nothing in training or in the check. It adds two diagnostics. Each
process records them in `diagnostics/diagnostics-<label>.json`, and neither changes an
exit status.

**Deterministic mode.** `--deterministic` (`ENGTEST_DETERMINISTIC=1` in the job) runs
the training process under `torch.use_deterministic_algorithms(True, warn_only=True)`
and `torch.backends.mkldnn.deterministic = True`:

- In torch 2.10's source, either switch asks oneDNN's XPU matrix multiply for its
  deterministic mode when the oneDNN build supports it.
- The first switch also selects deterministic versions of operations, such as indexed
  accumulation, where torch has them.
- An operation with no deterministic version warns instead of stopping the run. The
  process counts these warnings by operation and records the list.

The four switches (`deterministic_algorithms`, `deterministic_warn_only`,
`mkldnn_deterministic`, `fill_uninitialized_memory`) are part of every run's runtime
identity, so part-b must use part-a's setting. Job 2 also refuses an
`ENGTEST_DETERMINISTIC` other than job 1's.

Whether training then repeats on this platform is what the run measures. The check's
bitwise flags and the distances answer it, and the alert list names what is left. FP32
is not an option: an FP32 copy of U2 needs about twice the BF16 run's 36.4 GB peak,
more than one tile's 64 GB.

**Held-out scores.** Job 1 also extracts the 100 PRI-36 `development` objects into
`features-heldout/`. They come from 85 groups, all from the original train split, and
share no candidate or group with the 416 `fit` objects; `check_heldout_features`
refuses any overlap. The `test` split is not used. After training, each process scores
these projectors:

| Job | Process | Scores |
|---|---|---|
| 1 | part-a | `reference:16`, `reference:0` (the initial projector), `run:8`, `reference:8` |
| 2 | part-b | `run:16`, `run:8` (part-a's checkpoint, scored again in the new job) |

A score runs every admitted held-out sample once, with the training forward and
objective and no backward pass or optimizer step:

- Its masks are fixed. Each sample's compile seed is a SHA256 function of its
  candidate index, so every score sees the same batches, and the RNG state is restored
  afterwards.
- It records each sample's loss and supervised (masked answer) token count, their
  mean, the token-weighted mean and a digest of the batches.
- A score that would cross the deadline is skipped. A refused or failed score is
  recorded with its reason, and the run's outcome stands.

The pairs measure, on one fixed set:

- `run:8` against `reference:8`: two un-resumed projectors from one process, with the
  same features and schedule. This is the noise floor within one job.
- `run:8` in job 2 against job 1: one checkpoint scored in two jobs.
- `run:16` against `reference:16`: the resumed projector against the uninterrupted
  one.
- `reference:0` against `reference:16`: what 16 steps changed.

A held-out loss is an engineering diagnostic like the training loss. It supports no
claim and does not change the PRI-36 hold.

## Results of v4

Jobs 9266643 and 9266965 ran at commit 40dfcf5, in BF16 on one tile, with
`ENGTEST_DETERMINISTIC=1`. Both exited 0, using 0.81 and 0.57 node-hours. Job 2 ran on a
different device of the same model. The comparison (PRI-50's frozen criterion v1) was
fixed before job 1 was created, and the board recomputed every value below from a
hash-verified copy of both jobs' outputs.

| Quantity | Result | Tolerance |
|---|---|---|
| Micro-step losses outside tolerance | 0 of 64; every difference is exactly 0 | none |
| Final projector distance, relative to the reference weights | 0 | ≤ 1% |
| Final projector distance, relative to the reference's movement | 0 | ≤ 10% |

- The continuity check, unchanged since v3, passed. Its in-job report is byte-identical
  to the board's own run of the same checker.
- All 64 micro-step losses are bitwise equal: part-a against the reference for steps
  1–8, and part-b against it for steps 9–16.
- At step 8 (part-a and the reference) and at step 16 (part-b and the reference), the
  checkpoints hold byte-identical projector and AdamW states, RNG states (Python, NumPy,
  torch CPU and device), step, data cursor and configuration. Only their labels differ.
- The held-out score pairs that should match did, object by object: part-a's step 8
  against the reference's step 8, the same part-a checkpoint scored again in job 2, and
  part-b's step 16 against the reference's step 16.
- The reference's token-weighted held-out loss was 4.40 at step 0, 4.04 at step 8 and
  3.88 at step 16. Like the training loss, it is a diagnostic only.
- All four deterministic switches were on in both jobs, and no operation warned that it
  lacks a deterministic version. Zero warnings do not prove that every kernel is
  deterministic.
- The median step took 15.45 s (part-a), 15.56 s (reference) and 15.49 s (part-b), and
  peak allocated device memory was 36.40, 36.40 and 36.11 GB.

This is one resumed run against one uninterrupted reference. In deterministic mode,
that resume reproduced the uninterrupted run exactly, across two processes and two
devices. It does not show restart equivalence in general or that every kernel is
deterministic, and the known v3 results shaped the criterion, so it is not an
independent validation.

Round 4 of the native path (07ad030), merged after these jobs, changes
`src/backends/u2_native.py` and so the implementation digest in every projector
manifest. Resuming from or scoring a v4 checkpoint is therefore refused under the
merged tree, and rerunning or extending the v4 jobs needs commit 40dfcf5.

## Changes after review

Review of this change (PR 12) found twelve defects, fixed after the v4 jobs. Each fix
has a test that fails without it. The v4 results above stay those of 40dfcf5; none of
the defects arose in those jobs, as each item says:

- **Global policy with accumulation.** Averaging per-micro-step means is not the global
  policy's one weighted mean, so the global policy is now refused with more than one
  micro-step per step. v4 used the reference policy.
- **FP32 islands under autocast.** An enclosing autocast region ran the projector and
  the router's gate logits in BF16 or FP16. Both now switch autocast off on their
  device. Nothing in v4 enabled autocast.
- **Text-only batches.** A batch without prefix rows skipped the projector, so its loss
  had no graph and `backward()` failed. The forward now projects every batch. Every v4
  sample had its 273 feature rows.
- **Initial projector.** `torch.manual_seed` inside the forked RNG also reseeded the
  accelerator generators, which the fork did not restore. Only the CPU generator is
  seeded now. Training draws no device random numbers.
- **Interrupted commits.** A checkpoint left behind by a stop before `latest.json` named
  it blocked saving that step again after a resume. A resume now sets such files aside
  (see **Checkpoints, resume and stopping**). No v4 process stopped there.
- **Resume identities.** A resume compared only the context, step and cursor, so it
  accepted a change of software, device model or deterministic switches that only the
  continuity check would catch. Checkpoints now carry the run identities, and a resume
  refuses any change beyond the job id and the device `uuid=`. In v4 the continuity
  check found the recorded identities equal apart from those two.
- **Incomplete runtime identities.** A nonempty runtime record passed even with fields
  missing from all three runs. Every field is now required and checked.
- **Incomplete checkpoints.** A checkpoint without optimizer or RNG state passed, and
  two missing optimizer states compared equal. Both are now required and checked.
- **Module setup.** A failed `module purge` let the step load its modules over the
  inherited ones and launch. It now stops the step with status 4.
- **Tracked changes.** Job 2 compared only the two commits. Both jobs must now have run
  on a clean tracked tree (see **What runs**).
- **Held-out estimate.** A refused held-out score, which takes seconds, replaced the
  first-score estimate, so a later score could start too close to the deadline. Only a
  scored target replaces it now.

These fixes edit `u2_native.py` and `projector.py`, so the implementation digest changes
again, and v4's checkpoints carry no run identities: under this tree a v4 checkpoint
cannot be resumed or scored, as under round 4. The v4 records and checkpoints have not
been re-checked against the stricter runtime and checkpoint checks.

## Deviations from the requested design, and why

1. **The extractor is standalone.** It mirrors the 935d2ba spectrum path, because that code is not on the PR4 branch and this change adds files only.
2. **AION is checked by file bytes, not by the snapshot name.** The board recorded the Aurora copy's revision as unverified. The snapshot directory name is an explicit `--aion-revision` argument, and symlinks may not leave the repository directory.
3. **Each micro-step holds one sample.** 273 feature rows plus the prompt and caption must fit the 768-position native limit. Captions that do not fit are excluded and recorded, never cut.
4. **The reference run shares part-a's process.** This avoids a third U2 load of 20–25 minutes. The resume itself still happens in a new process, in the second job. Training draws no global RNG state (above), so the reference computes the same numbers after part-a as it would in a fresh process.
5. **On XPU, losses and weights are checked within tolerances.** On CPU the tests prove exact resume.
6. **Global RNG states are saved and restored although training draws none of them.** A resumed process therefore leaves the RNG exactly where an uninterrupted one would.
7. **The fixed held-out set is the `development` split, not `test`.** It is scored repeatedly while the protocol is still changing, so the `test` split stays unseen. Using `test` instead would be a small change to the extractor's split list and the job's `--split` argument.

## Job plan, outputs and storage

**Resources.** Two debug jobs, each one node for at most 1:00:00 walltime, on
`ModCon`, with `filesystems=flare`. Add `home` if any input lives in home. Job 2 is
submitted after job 1 ends with status 0. Jobs 9260742 and 9262160 used 0.57 and 0.39
node-hours, and v4's jobs 9266643 and 9266965 used 0.81 and 0.57 (48 and 34 minutes);
the hard cap is 1.0 each (2.0 for the test).

**Version 4 adds**, in BF16 at the measured speed: about a minute for the held-out
extraction, about 80 s for the held-out data plan (100 new captions), and 2–3 minutes
per held-out score, four in job 1 and two in job 2. Job 1 then needs about 40 minutes
and job 2 about 30. The reference's data plan should take seconds instead of about
343 s, because the codec keeps the encodings part-a's plan accepted.

Deterministic mode did not slow training measurably: in v4's jobs the median step took
15.45–15.56 s, against 15.5 s in job 9258684 with it off. A slower step would first
cost held-out scores, which are skipped without failing the job. If a step became more
than about 4 times slower, the reference itself could not finish in job 1: a deadline
stop, exit 3, which job 2 refuses.

**Time estimates**, from job 9258684:

- extraction: 25 s;
- start-up of each training process before its first step: 20 min (part-a) and
  25 min (part-b);
- one optimizer step of 4 micro-steps: median 15.5 s;
- each training run's fixed cost beyond its steps (data plan, final checkpoint, full
  frozen rehash): about 50 s.

Job 1 is therefore about 33 minutes: extraction, one start-up, 8 part-a steps and 16
reference steps. Job 2 is about the same: one start-up, 8 part-b steps and the check,
whose start-up has not been measured (job 9258684 stopped before it). The deadline
guard bounds each job's training; the check is bounded only by the walltime, and a
check cut short can be rerun on the retained outputs.

**Exit status.** A job stops at its first failing step and exits with its
status: 2 refused (an input, manifest or runtime check failed closed, or job 2 found
job 1 unusable), 1 failed, 3 deadline stop (a resumable checkpoint remains), 4 module
or directory setup failed. `steps.tsv` records each step's status and times.

**Outputs.** Each job writes one new directory, `<output-root>/u2-engtest-<jobid>/`, on
flare. Job 2 reads job 1's directory and never writes to it:

| Job | Output | Size |
|---|---|---|
| 1 | `features/`: `features.npy` (416 × 273 × 768 FP32), codec tokens, `samples.jsonl`, `manifest.json` | about 350 MB |
| 1 | `features-heldout/`: the same files for the 100 `development` objects | about 85 MB |
| 1 | `run/` (part-a) and `reference/`: data plan, step logs (loss, gradient norm, step time and peak memory per step), run records, U2 provenance; one checkpoint for part-a, two (steps 8 and 16) for the reference | about 60 MB |
| 2 | `run/`: a copy of job 1's `run/`, then part-b's step log, record and checkpoint | about 40 MB |
| 2 | `continuity.json` | small |
| both | `diagnostics/diagnostics-<label>.json`: the deterministic switches, alert counts and held-out scores | small |
| both | `steps.tsv`, and a copy of the env file, the part, the determinism setting, the held-out extraction status, repository HEAD and tracked-change status, and module lists under `inputs/` and `logs/` | small |

Total: about 0.55 GB. Nothing is published.

## Site facts needed before submission

Put these in an env file on flare and pass it with
`qsub -v ENGTEST_ENV=<env file>,ENGTEST_PART=1`, then
`qsub -v ENGTEST_ENV=<env file>,ENGTEST_PART=2,ENGTEST_RESUME_JOB=<job 1 number>`.
It must hold paths only, never tokens or secrets.

| Variable | Meaning |
|---|---|
| `ENGTEST_REPO` | PRISM checkout at the engineering-test commit, with no tracked change (job 2 refuses otherwise). Optionally set `ENGTEST_EXPECTED_COMMIT`. |
| `ENGTEST_OUTPUT_ROOT` | Existing parent directory on flare |
| `ENGTEST_DATASET_ROOT` | AstroPRISM release root (77c5775…) |
| `ENGTEST_AION_MODULES`, `ENGTEST_AION_PYTHON` | Modules and Python with polymathic-aion 0.0.2 |
| `ENGTEST_AION_CACHE_DIR`, `ENGTEST_AION_REVISION` | HF cache holding `models--polymathic-ai--aion-base`, and its snapshot name (40 hex) |
| `ENGTEST_PARITY_MODULES`, `ENGTEST_PARITY_PYTHON` | The Phase B U2 parity environment |
| `ENGTEST_U2_SOURCE_ROOT`, `ENGTEST_U2_SOURCE_MANIFEST`, `ENGTEST_U2_SOURCE_MANIFEST_SHA256` | U2 source and its six-entry preflight list |
| `ENGTEST_U2_IMPORTED_SOURCE_MANIFEST`, `ENGTEST_U2_IMPORTED_SOURCE_MANIFEST_SHA256` | The imported-source trust manifest (Phase B's `imported_source_manifest`) |
| `ENGTEST_U2_CHECKPOINT_ROOT`, `ENGTEST_U2_ASSET_MANIFEST`, `ENGTEST_U2_ASSET_MANIFEST_SHA256` | U2 weights (`nvidia`) and the asset manifest |
| Optional: `ENGTEST_MODULE_USE`, `ENGTEST_AION_DEVICE`, `ENGTEST_LAUNCH_FLAGS` | Default device `xpu:0`; default flags `-n 1 -ppn 1 --cpu-bind depth --depth 8` |
| Optional: `ENGTEST_DETERMINISTIC` | `1` runs both training processes in deterministic mode; default `0`. Job 2 must use job 1's value |

Read-only checks that confirm them:

```bash
git -C <repo> rev-parse HEAD; git -C <repo> status --porcelain --untracked-files=no
cd <dataset-root> && sha256sum SHA256SUMS && sha256sum -c --quiet SHA256SUMS
cd <repo> && for split in fit development; do
  <aion-python> tools/u2_engtest/extract_aion_spectrum_features.py --check-inputs \
    --split "${split}" --dataset-root <dataset-root> --purpose engineering-test
done  # counts only: loads no model and writes nothing
ls <aion-cache>/models--polymathic-ai--aion-base/snapshots/
sha256sum <aion-cache>/models--polymathic-ai--aion-base/snapshots/<rev>/model.safetensors \
          <aion-cache>/models--polymathic-ai--aion-base/snapshots/<rev>/codecs/spectrum/model.safetensors
<aion-python> -c 'import importlib.metadata as m; print(m.version("polymathic-aion"), m.version("torch"))'
sha256sum <u2-source-manifest> <u2-imported-source-manifest> <u2-asset-manifest>
<parity-python> -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'
module avail frameworks 2>&1 | tail -n 5
df -h <output-root>; myprojectquotas
qstat -Qf debug | grep -E 'resources_max|enabled|started'
```

`torch.xpu.is_available()` is only meaningful on a compute node. The job records it
and the device properties in each run record.

## What this test does not show

- Anything about caption quality, alignment or science.
- Multi-tile or multi-node behaviour.
- Throughput beyond one tile, or the full 768-feature-row profile with longer captions.
