# U2 BF16 first-step screen (protocol v2.1): qualification, runtime account, operations

**Status.** Candidate package for Evaluation's independent review and the v2.1 freeze
check. It is not a result. It awards no acceptance, freezes nothing and authorizes no
job; neither the driver nor the scorer can self-award acceptance.

**Builder.** A Claude Code session acting for the board user, in an isolated clone on
branch `u2-v2-first-step-screen`. The builder is not the reviewer. Nothing is pushed.

**Base.** Fork main `be18440a0737fd72ca44107c504a6c8e0e900f89` (tree
`0b70373519440cd2866502268bf9f5cd240e3af4`). Additive only: this file and the four
files below. No tracked file is modified.

## 1. Package

| File | SHA256 | Lines |
|---|---|---|
| `tools/parity/u2_text_v2.py` (observer, driver) | `34bf25bac217810e95dfa4baed93a86efe2ba588a41065947258e0eb240cba41` | 1039 |
| `tools/parity/u2_text_v2_score.py` (scorer) | `dfbba2069acd4b4357499483b87297781519e392d1cf01898ce275dcda6020a6` | 817 |
| `tests/test_u2_text_v2_observer.py` | `bf20e39084bc3d87f6b46ea099e4d321111aa6ab2563228fbc8637769fa89beb` | 706 |
| `tests/test_u2_text_v2_scorer.py` | `93b05093902e57b5e5822f456ca6a9367ec779fb34b4e9d8fa7baeea92e7efc0` | 226 |

Frozen inputs, checked byte-identical by a test: `tools/parity/u2_text.py` (v1 evaluator)
`74366e7678bbefa3d6b7ffd54b76478759e76f6bed07140cee9a8cd961ec691e`, and
`tests/fixtures/u2_aurora_text_parity_v1.json`
`103aeddaf7175f74513f29ca748d3b331726468b5d35fdeff033079c9843c48f`.

**Driver.** Cases `short_final_block` then `empty_user`; each runs O0, P0, P1, O1. O is
the actual pinned `generate_text_bd`; P is the actual `U2TextRuntime.generate` through
`U2ReferenceAdapter`. Prompts and settings come from the frozen v1 fixture, and every RNG
stream is reset to 1729 before each path. The v1 observer records the first model call.
After the completed first sampler step a `ProbeStop` (`BaseException`) is raised from the
generator frame, so the generator's own no_grad/inference_mode contexts unwind. A second
model invocation is refused unexecuted. `probe_complete` is never an EOA or length
terminal.

- Binding-level `verify_binding()` runs before and after every forward. Full verification
  runs only at the two session boundaries; v1 ran it before and after every path (section 3).
- Each capture writes its trace, events, BF16 raw logits, attention mask, and FP64
  candidate and selection confidence.
- The driver refuses to start if the v1 evaluator or fixture bytes differ, or if the PRISM
  tree is not clean. It also refuses if the run context lacks a `REQUIRED_CONTEXT` key, or
  if its v2 observer or scorer hash differs from the executing file.
- It refuses an output directory that overlaps an input, or that already holds a result,
  a manifest or an evidence-suffixed file.
- `finalize` hashes the evidence, scores it, and writes `result.json` and
  `artifact-manifest.json` once, with exclusive create.
- Exit codes are 1 for FAIL-screen, 3 for a pass candidate pending review, and 2
  otherwise; never 0.

**Scorer.**
- **Differences:** taken in FP64 from the recorded values, as max |a − b| with the first
  row-major location. Quantities are raw logits and candidate confidence.
- **Quantities:** S = max|O0 − O1|, H = max|P0 − P1|, and G = max over P0−O0, P0−O1,
  P1−O0 and P1−O1.
- **Threshold:** T = min(2·max(S, floor), 2B), with floors 0.02 (logits) and 0.002
  (confidence).
- **B (from Phase B):** short_final_block B_L 0.75 and B_C 0.03577305730309277;
  empty_user B_L 0.2265625 and B_C 0.017387685135133252.
- **Gates:** G ≤ T and H ≤ T. Calibration is valid iff S ≤ 2B. Otherwise the result is
  UNRESOLVED, unless an exceedance of the 2B cap is observed, which is FAIL.
- **Discrete and comparability checks:** quota, reveal indices, candidate IDs and
  post-selection IDs, and comparability of the recorded inputs.
- **Synthetic label:** anything other than `strict-local-u2-v1` on XPU is labelled
  `SYNTHETIC-QUALIFICATION-ONLY`, with the would-be outcome in `synthetic_outcome`.
- **CLI:** `u2_text_v2_score.py --evidence-dir DIR --output FILE` verifies every manifest
  entry first and refuses output inside DIR. It uses the driver's exit codes, but synthetic
  evidence never exits 3.

## 2. Offline qualification (synthetic only)

**Real in these tests:**
- the pinned oracle source `70f21c1`, each `SOURCE_HASHES` file verified before import;
- the actual `generate_text_bd`;
- `U2TextRuntime.generate` through `U2ReferenceAdapter`;
- `BoundCheckpoint` binding checks;
- the fixture's prompts and settings;
- v1's observer and `finish_step`.

**Synthetic:**
- the model: deterministic BF16 logits over all 157,184 columns, one row per masked
  block position;
- the tokenizer and renderer, the preflight bundle, the CPU device and the runtime id.

**Not exercisable here:**
- `prompt_vocab_size`: the runtime requires it to equal the preflight tokenizer
  vocabulary, and the synthetic bundle has 18 tokens;
- XPU numerics;
- real checkpoint loading and full-verification timing;
- PBS, PALS and the watchdog.

Local CPU with OMP/MKL at 2 threads, Python 3.10.19, torch 2.9.1, pytest 9.0.1:

| Run | Result | Walltime |
|---|---|---|
| the two v2 test files, `U2_PHASE_B_RESULT` set | 101 passed (26 observer, 75 scorer), no warnings | 19.9 s (deletion test 17.1 s) |
| `test_u2_checkpoint.py`, `U2_PINNED_SOURCE_DIR` unset | 111 passed, 2 skipped | 0.7 s |
| the other 10 `tests/test_u2_*.py` files, v2 files first | 710 passed, 107 subtests | 56.8 s |
| the same 8 v1 files alone | 609 passed, 107 subtests | 37.5 s |

- **Totals:** 821 passed and 2 skipped across the 11 U2 files.
- **Order effects:** none. The v2-first run equals v1 alone plus v2 alone (609 + 101).
- **One warning:** a `DeprecationWarning` from the locally installed `torch_geometric`, at
  import. It appears with or without the v2 files.

- **The two skipped tests:** `test_split_adaptation_changes_only_two_import_ast_nodes`
  and `test_tiny_genuine_pinned_split_cpu_forward_and_weights` are opt-in v1
  checkpoint-binder tests. They need an `upstream-source-manifest.json` beside the pinned
  source, which is not available locally, and they test code this branch does not change.
- **Not run:** the rest of the 148-file suite. Many of its files load Hugging Face or vLLM
  models, which risks downloads.
- **Phase B archive regression:** checks the archived `result.json` SHA256
  (`407dcd5012f37c9f5d81781c783bf67a4080d83b9c509cfe80af9354d14ff301`) and reproduces all
  four B constants exactly. It skips without the env var. No archive data is committed.
- **CLI check:** a finalized synthetic session re-scored by the CLI exits 2 and is labelled
  synthetic-only, with synthetic outcome pass-pending. The embedded outcome matches, the
  fail, missing and unlisted lists are empty, and `scorer_sha256` equals the hash above.

**Scenarios, observer and driver.**
- Each actual generator stops after its first step.
- The O0 and P0 first forwards match the v1 runner's first calls.
- Same-repetition pairs pass while a cross-repetition pair fails.
- PRISM self-disagreement fails.
- Invalid calibration with no observed failure is UNRESOLVED.
- Nonfinite logits fail on either path.
- A hook added after binding is refused before any forward; a global module hook is
  recorded and fails.
- A second invocation is refused unexecuted.
- The admission deadline refuses the forward and stops the session.
- SIGTERM mid-forward keeps partial evidence, finalizes, and scores UNRESOLVED.
- Tampered or altered evidence is UNRESOLVED.
- Stage-clock bounds and origin plausibility; termination deferred while finalizing.
- View strides and FP64 sidecar round trip.
- `execute` writes a scored result for each admission refusal, and refuses output inside
  an input.
- Deleting any recorded field never yields FAIL.

**Scenarios, scorer.**
- All three threshold regimes: floor, proportional and cap.
- Every gated pair (H and the four G pairs) passes at exactly T and fails one ulp above,
  for both cases, both quantities and each regime: 60 tests.
- S is never gated; without S only the 2B cap applies.
- Invalid calibration rules; FP64 differences from BF16 values.
- FAIL precedence; no pass candidate unless measured and complete.
- Frozen constants match the fixture, the runtime quota formula and the v1 evaluator.

**Defects found and fixed during qualification.**
1. Interrupted evidence scored FAIL. The SIGTERM test showed FAIL findings coming from
   fields that were never written.
2. 22 more absence-to-FAIL paths. One test deletes, one at a time, every result,
   identity and runtime field, and every capture, call and sidecar field of
   `short_final_block-O0` and `empty_user-P1`.
   - **Found:** examples include `attention_mask`, `input_layouts`, `transfer_quota`,
     `selected_absolute_indices`, `candidate_ids`, and a sidecar's dtype or shape.
   - **Fix:** checks now run only on fields that are present. Missing-field checks were
     added for 19 capture fields, 8 result fields, the first-step fields and the capture
     order.
   - **Now required:** no deletion yields FAIL, and only the fields under decision 3
     leave the outcome unchanged.
3. `embedded_status_matches` compared only `status`, which never changes for synthetic
   evidence, so a disagreeing re-score went unseen. It now compares the outcome as well,
   and the tamper test checks both directions.

**Design decisions for Evaluation to rule on.**
1. **Absence never FAILs.** Only a recorded value can show a violation; absence is
   UNRESOLVED.
2. **Integrity first.** If retained bytes differ from the manifest, failure findings are
   still reported, but the outcome is UNRESOLVED and
   `fail_findings_on_unverified_evidence` is true. Altered evidence is not an observation
   of the run.
3. **Not gated** (deletion leaves a pass candidate):
   - top-level `artifacts` and `status`;
   - in a call, the diagnostics `argmax_ties`, `near_tie_margins`,
     `selection_boundary_ties`, `diagnostic_candidate_ids`,
     `diagnostic_candidate_confidence`, `processed_positions_on_return` and `allocator`;
   - `candidate_confidence` (its FP64 sidecar is gated);
   - the observation records `observed_candidate_ids`, `selection_observation`,
     `first_step_observation` and `confidence_layouts`;
   - per-call copies of the capture labels: `case_id`, `label`, `path` and `repetition`;
   - `exception`, which is null unless the forward raised. A non-null value is gated as
     a forward that did not return.
4. **Unlisted files are reported in `unlisted_files`, not gated.** The job script puts
   `stdout.log`, `stderr.log` and `exit-status.json` in the output directory by design,
   as v1 did.
5. **request_id differs from v1:** v2 uses capture labels such as `short_final_block-O0`.

## 3. Runtime and storage account

**Phase B timings.** Job 9085615 ran the v1 driver over 24 paths. These timings come from
file times in its archived remote inventory, at 1 s resolution. They are measured from
04:43:38Z, when `results/` was modified as the output directory was created, seconds
after the job started.

| Interval | Observed | Cause |
|---|---|---|
| start → first logits | 864 s | setup, one full verification (`u2_text.py:430`), first forward |
| forward → next forward | 4–5 s, all paths | binding checks, forward, logits write, sampler step |
| last event → trace | 27–28 s, all paths | post-path full verification (`u2_text.py:476`) |
| trace → next path's first logits | 27–31 s | pre-path full verification, preamble, first forward |
| last trace → manifest | 78 s | post-session full verification (`u2_text.py:1022`), evidence hashing, the 16.8 MB `result.json` |
| start → last file | 2905 s | |

**v2 estimate.** Each v1 path spent about 55 s in two full verifications; v2 has no
per-path full verification.

| Stage | Estimate | Basis |
|---|---|---|
| setup, pre-session full verification, first forward | ≈ 864 s | measured v1 equivalent |
| 7 further single-forward captures | 32–60 s | ≈ 4.5–8.5 s each: one forward cycle (4–5 s) plus up to 4 s of preamble (the 27–31 s lead minus its ≈ 27 s verification) |
| post-session full verification | ≈ 28 s | measured 27–28 s |
| finalize: hash ≈ 20 MB, score, write | ≤ 15 s | allocation; 0.08 s for the synthetic session on CPU |
| **total** | **≈ 925–970 s (15.4–16.2 min)** | 26–27% of 3600 s; 0.26–0.27 of 1.0 node-hour |

- This is an estimate, not a bound. Setup includes checkpoint loading from Lustre and can
  vary between jobs.
- Under v1's schedule (setup ≤ 900 s), Phase B's measured 864 s would have left 36 s (4%).

**Storage.**

| Item | Bytes | Basis |
|---|---|---|
| BF16 raw logits, 8 files | 7,544,832 | exact: 4 × (4 + 2) rows × 157,184 × 2 B. Matches the synthetic run and Phase B's 628,736 B empty_user first-block file |
| traces, events, masks, FP64 confidence (40 files) | 153,072 | measured synthetic; the records are the same size as real ones |
| `result.json` | ≈ 12.6 MB | 183,232 B synthetic + Phase B's identity block re-serialized (12,409,213 B) + its 13,764 B runtime block. The identity block is mostly the model binding provenance (6.0 MB) and the strict-load report (4.2 MB, which the provenance also contains, as in v1) |
| `artifact-manifest.json` | 8,949 | measured synthetic |
| session journal, job logs, exit status | < 0.1 MB | not exercised synthetically |
| **total retained** | **≈ 20.4 MB** | ≈ 8% of 256 MiB; no checkpoint copy, no other scratch |

**Resources used to build this package.** Local CPU only, ≤ 2 threads. All test runs
together: under 10 min of walltime and under 15 CPU-min. Scratch: under 10 MB. No
accelerator, weights, downloads or installs.

## 4. Operational addendum

This section replaces protocol v2.1's v1-era allocation: at most 1097 s, setup ≤ 900 s,
stop admitting forwards at 1020 s, and finalize by 1080 s.

**Schedule**, in seconds from the origin captured on the job script's first executable
line:

| Deadline | s | Enforced by | Effect if missed |
|---|---|---|---|
| `setup_complete_by` | 2100 | driver | no forward is admitted |
| `stop_admitting_forwards_at` | 2700 | driver | the forward is refused unexecuted and recorded; session stops |
| `final_verification_start_by` | 3060 | driver | post-session full verification skipped and recorded |
| `finalize_by` | 3300 | driver | recorded as a failure reason; evidence still written |
| watchdog SIGTERM | 3420 | job script, `timeout` | driver finalizes partial evidence |
| watchdog SIGKILL | 3480 | job script, `timeout -k 60` | hard kill; no result means UNRESOLVED |
| PBS walltime | 3600 | PBS | |

- A missed deadline gives UNRESOLVED. It never gives PASS, and never FAIL on its own.
- One job only: no retry and no chaining.
- The origin falls after PBS's start by the prologue time, which the 120 s between
  SIGKILL and walltime absorbs.

**Command template.** This follows Phase B's `plan/job.sh`, generated by
`tools/launch_aurora_u2_parity.py`. Changes are marked `v2:`, and `<...>` values are fixed
in the launch packet.

```bash
#!/bin/bash
# Generated plan only. Execution needs separate operator admission.
#PBS -N u2-parity
#PBS -A ModCon
#PBS -q debug
#PBS -l select=1
#PBS -l walltime=01:00:00
#PBS -l filesystems=flare:home
#PBS -o u2-pbs.stdout.log
#PBS -e u2-pbs.stderr.log
origin_epoch_s=$(date +%s.%N)   # v2: first executable line; the schedule origin
set -euo pipefail
umask 077
# ... v1 checks unchanged: PBS_JOBID, PBS_NODEFILE, check_path for every input ...
out=<new output directory>
mkdir -- "$out"
finish() {
    rc=$?
    trap - EXIT
    hard_kill=false; [[ $rc -eq 137 ]] && hard_kill=true   # v2
    printf '{"schema_version":1,"exit_code":%d,"hard_kill":%s,"origin_epoch_s":%s,"launch_id":"<launch id>"}\n' \
        "$rc" "$hard_kill" "$origin_epoch_s" > "$out/exit-status.json"
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > "$out/stdout.log" 2> "$out/stderr.log"
# ... v1 environment scrub, offline flags and module block unchanged ...
cd -- <clean PRISM checkout at the reviewed commit>
# ... v1 identity-file SHA256 checks, v2: plus u2_text_v2.py and u2_text_v2_score.py ...
remaining=$(awk -v o="$origin_epoch_s" -v n="$(date +%s.%N)" \
    'BEGIN { r = 3420 - (n - o); printf "%.3f", (r > 1 ? r : 1) }')   # v2: TERM at 3420 s
timeout --signal=TERM --kill-after=60 "$remaining" \
    /opt/cray/pals/1.8/bin/mpiexec -n 1 --ppn 1 <python> tools/parity/u2_text_v2.py \
    --source-root <oracle source> --checkpoint-root <checkpoint> --output-dir "$out" \
    --acceptance-file <fixture> --asset-manifest <asset manifest> \
    --source-manifest <source manifest> --run-context <run context> \
    --device xpu:0 --dtype bfloat16 --deadline-origin-epoch-s "$origin_epoch_s"
```

**`exit-status.json` codes:**

| Code | Meaning |
|---|---|
| 1 | FAIL-screen |
| 3 | pass candidate pending review |
| 2 | anything else |
| 124 | the watchdog's TERM ended the run; if the driver received it, `result.json` records `termination` |
| 137 | SIGKILL; `hard_kill` is true |
| 143 | the job script itself received TERM, for example from `qdel` |

- **Codes 1, 2 and 3** pass through `mpiexec` and `timeout` unchanged. Phase B's
  `exit-status.json` recorded the v1 driver's exit 1 (result `fail`) through the same
  `mpiexec`.
- **Codes 124 and 137** are GNU `timeout`'s documented codes: 124 on timeout without
  `--preserve-status`, and 137 when KILL is sent.
- **Local check:** a scaled local copy of the control flow gave exactly 2, 124, and 137
  with `hard_kill` true, and wrote valid JSON each time. That copy sent TERM at 2 s and
  KILL 1 s later, used a stand-in Python child, and ran on macOS's BSD `timeout`. It checks
  the shell logic only, not PALS or PBS.

**Open items for the launch packet.** The packet must still be separately reviewed.
1. **TERM forwarding is unverified.** TERM may not reach the Python rank through PALS
   `mpiexec`; this was not verified here.
   - **Why the risk is bounded:** the driver's own deadlines do not depend on the signal,
     and nothing passes without a finalized, verified result. If TERM is not forwarded,
     the KILL at 3480 s or PBS at 3600 s ends the run, and the result is UNRESOLVED.
   - **Decision for Infrastructure:** confirm forwarding, or run the single process
     without `mpiexec`.
2. **The walltime needs explicit approval.** 3600 s exceeds the earlier 1097 s ceiling
   (0.304722 node-hours), so the board must approve 1.0 node-hour at launch.
3. **The packet fixes the remaining details.** It must fix allocation, command, storage
   paths, hashes and the watchdog. The run context needs every `REQUIRED_CONTEXT` key,
   with `v2_observer_sha256` and `v2_scorer_sha256` equal to section 1. The checkout must
   be clean at the reviewed commit.

**Reproducing the tests.** The U2 loaders refuse symlinked inputs, so use a
symlink-free source path. On macOS that means `/private/tmp/...` rather than `/tmp/...`.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
U2_PINNED_SOURCE_DIR=<pinned 70f21c1 source copy> \
U2_PHASE_B_RESULT=<archived Phase B full-01/result.json> \
python -I -B -m pytest tests/test_u2_text_v2_observer.py tests/test_u2_text_v2_scorer.py \
    -q -p no:cacheprovider
```
