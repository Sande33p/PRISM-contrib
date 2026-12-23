# U2 BF16 first-step screen (protocol v2.1): qualification, runtime account, operations

**Status.** Candidate package, revision 3, for Evaluation's re-review and the v2.1 freeze
check.
- **Review r2** of revision 2 (`21f507a`) requested changes, findings R2-1 to R2-4, and
  did not adopt addendum A1.
- **Review r1** of revision 1 (`4f43a8a`) requested changes, findings F1–F5.
- **Section 3** maps each finding to its change and tests.

This is not a result. It awards no acceptance, freezes nothing and authorizes no job;
neither the driver nor the scorer can self-award acceptance.

**Builder.** A Claude Code session acting for the board user, in an isolated clone on
branch `u2-v2-first-step-screen`. The builder is not the reviewer. Nothing is pushed.

**Base.** Fork main `be18440a0737fd72ca44107c504a6c8e0e900f89` (tree
`0b70373519440cd2866502268bf9f5cd240e3af4`).
- Additive only: this file, the operational addendum draft and the four files in
  section 1.
- No tracked file is modified.

## 1. Package

| File | SHA256 | Lines |
|---|---|---|
| `tools/parity/u2_text_v2.py` (observer, driver) | `6702e50f83464a9c1d398beafbc65a7d1a928b61d9868fd7b70fb3ef3e9eef22` | 1204 |
| `tools/parity/u2_text_v2_score.py` (scorer) | `53096457fadd49fd80e3108627355b62250630c5da70d6d7a5ca04692162d3b6` | 2203 |
| `tests/test_u2_text_v2_observer.py` | `312d1d343fc4fb01443eabc9dde2ef71ebd7f22c51d7a2b9d661939e0af48479` | 1548 |
| `tests/test_u2_text_v2_scorer.py` | `d35536f3ac23f014a5befa957ea28d19ac163d38a0bfa876635f29ba1a3a0475` | 604 |
| `tools/parity/U2_TEXT_V2_ADDENDUM.md` (operational addendum, draft A1, reissued) | `d40770a4bcc9c794b2df5c38677a918976111c872d230b2dd76152c2a79ad9e0` | 254 |

**Frozen inputs,** checked byte-identical by a test:
- `tools/parity/u2_text.py` (v1 evaluator):
  `74366e7678bbefa3d6b7ffd54b76478759e76f6bed07140cee9a8cd961ec691e`;
- `tests/fixtures/u2_aurora_text_parity_v1.json`:
  `103aeddaf7175f74513f29ca748d3b331726468b5d35fdeff033079c9843c48f`.

**Driver.**
- **Cases and paths:** cases `short_final_block` then `empty_user`; each runs O0, P0, P1,
  O1.
  - O is the actual pinned `generate_text_bd`.
  - P is the actual `U2TextRuntime.generate` through `U2ReferenceAdapter`.
- **Inputs:** prompts and settings come from the frozen v1 fixture. Every RNG stream is
  reset to 1729 before each path.
- **The probe:**
  - The v1 observer records the first model call.
  - After the completed first sampler step, a `ProbeStop` (`BaseException`) is raised from
    the generator frame, so the generator's own no_grad/inference_mode contexts unwind.
  - A second model invocation is refused unexecuted.
  - `probe_complete` is never an EOA or length terminal.

- **Binding checks.** Binding-level `verify_binding()` runs before and after every
  forward. Full verification runs only at the two session boundaries; v1 ran it before
  and after every path (section 4).
  - The post-session check is skipped and recorded past `final_verification_start_by`, or
    once a signal arrived.
  - Its record reads `interrupted before completion` until the check returns.
- **Per capture,** the driver writes the trace, events, BF16 raw logits, attention mask,
  and FP64 candidate and selection confidence.
- **Refusals before any forward,** each recorded in a finalized, scored result:
  - the v1 evaluator or fixture bytes differ;
  - the PRISM tree is not clean;
  - the run context lacks a `REQUIRED_CONTEXT` key;
  - the executing v2 observer or scorer hash, PRISM commit or tree differs from the run
    context;
  - PBS allocation/module evidence is unavailable, or differs from the run context;
  - the device is not an explicit `xpu:N`;
  - new in revision 2: torch lacks one of the nine global module hook registries the
    screen records. This is checked before the checkpoint loads.
- **Output directory.** The driver refuses an output directory that overlaps an input, or
  that already holds any of these:
  - a result, a manifest or an evidence-suffixed file;
  - a receipt (new in revision 2);
  - a finalization marker or a withdrawn receipt (new in revision 3).
- **`finalize`.** It hashes the evidence and scores it. It then writes `result.json`,
  `artifact-manifest.json` and, last (new in revision 2), `finalization-receipt.json`.
  Each is written once, with exclusive create. New in revision 3 (R2-1):
  - each file is fsynced, and the directory after each step;
  - an in-progress marker is written first and removed last;
  - the receipt (schema 2) records when the evidence was durable, `evidence_written_s`;
  - the completion cutoff is a confirming check once the receipt is durable. A late clock
    read or a recorded signal there withdraws the receipt, by atomic replacement.

  The receipt, the cutoff, what they guarantee and the signal handling are specified in
  the addendum, section 2.
- **Exit codes:**
  - 1 for FAIL-screen;
  - 3 for a pass candidate pending review, only with the confirmed receipt;
  - 2 otherwise, including an error after finalization (new in revision 3, R2-4);
  - never 0.

**Scorer: numerical rule** (unchanged from revision 1, except finding dependencies).
- **Differences:** taken in FP64 from the recorded values, as max |a − b| with the first
  row-major location. Quantities are raw logits and candidate confidence.
- **Quantities:** S = max|O0 − O1|, H = max|P0 − P1|, and G = max over P0−O0, P0−O1,
  P1−O0 and P1−O1.
- **Threshold:** T = min(2·max(S, floor), 2B), with floors 0.02 (logits) and 0.002
  (confidence).
- **B (from Phase B):**
  - short_final_block: B_L 0.75 and B_C 0.03577305730309277;
  - empty_user: B_L 0.2265625 and B_C 0.017387685135133252.
- **Gates:** G ≤ T and H ≤ T. Calibration is valid if and only if S ≤ 2B. Otherwise the
  result is UNRESOLVED, unless an exceedance of the 2B cap is observed, which is FAIL.
- **What a violation rests on** (new in revision 3, R2-3). Each violation records the
  pair it is `between`, how it is proved (`proved_by`) and the captures it rests on
  (`rests_on`). Its finding names those captures' files for its quantity.
  - **Above the 2B cap** (`cap 2B`): it holds whatever S is, so it rests on its own pair.
  - **Otherwise** (`T from S`): it needs S, so it rests on O0 and O1 as well.
  - **Effect:** an unverified O0 or O1 file holds back every violation that needs T,
    which is then UNRESOLVED. A cap violation on verified files stays FAIL.
- **Discrete and comparability checks:** quota, reveal indices, candidate IDs and
  post-selection IDs, and comparability of the recorded inputs.

**Scorer: evidence rule** (revision 2).
- **Every recorded field is required, at every depth.** That covers:
  - the 14 result fields;
  - 32 identity fields (v1's 24 and v2's 8) and 13 runtime fields;
  - the 19 capture fields;
  - every per-call field, including the nested input and output layouts, model-entry
    context, hook registries, attention backend, timing, autocast and allocator records;
  - all four sidecars per call, masks included. Each must be listed in the hashed
    artifact list and verify.
- **Absent is UNRESOLVED.** A field or file that was not recorded, is null, is unlisted or
  is unreadable is missing evidence, never FAIL.
- **Recorded but wrong is FAIL.** Each of these mismatches fails:
  - **Frozen identities.** Twelve are compared field by field with their frozen values:
    the checkpoint repository, revision, variant and asset manifest; the oracle revision
    and six-file manifest; the protocol revision and body hash; the fixture and v1
    evaluator hashes; the special-token IDs; the renderer revision. A field outside a
    frozen record is FAIL.
  - **Formats.** The other 20 identity fields and 10 runtime fields must be well formed
    (`IDENTITY_FORMATS`, `RUNTIME_FORMATS`).
  - **Protocol values.** The protocol, dtype, attention backend, determinism settings,
    seed and case settings must equal v2.1's.
- **Redundant copies are optional, but must agree.** Each is checked against its source
  when present:
  - the per-call `label`, `case_id`, `path` and `repetition`;
  - `observed_candidate_ids`;
  - the `candidate_confidence` list, beside its FP64 sidecar.
- **The runtime's RNG receipts are required.** `seed_and_rng_state_hashes` holds one per
  capture, and each must agree with its capture's own receipt. A missing receipt is
  UNRESOLVED, and a differing one is FAIL.
- **Diagnostics are required and recomputed** from the verified logits and candidate
  files. These are `argmax_ties`, `diagnostic_candidate_ids`, `near_tie_margins.argmax`,
  `near_tie_margins.selection_boundary` and `selection_boundary_ties`.
  - `diagnostic_candidate_confidence` must match the FP64 softmax within 1e-10.
  - A disagreement is FAIL, resting on that file.
  - **The selection boundary** (new in revision 3, R2-2). Where one exists, its `kth`,
    `next` and `gap` must be finite numbers equal to the values recomputed from the
    verified confidence file.
    - A null or absent value is UNRESOLVED.
    - A value that is not a finite number, or a malformed record, is FAIL, resting on
      `result.json` alone.
    - A wrong number is FAIL, resting on the candidate-confidence file as well.
    - Where there is no boundary, only a null record agrees.
    - Change: a whole null record where a boundary exists is now UNRESOLVED. Revision 2
      failed it.
- **Launch identities bind to an independent admission record.** The CLI takes
  `--admission-record`: the run-context file the launch packet names, read from outside
  the evidence directory.
  - **The record:** it must hash to `run_context.sha256`, and `run_context.values` must
    agree with it. Its protocol revision and body must be v2.1's. A record naming a
    scorer other than the executing one is a tool mismatch, so UNRESOLVED.
  - **Must equal the record (FAIL otherwise):** the ten admitted identities, the three
    admitted runtime fields, and the observed allocation (job ID and modules).
  - **No record, or an unreadable one:** UNRESOLVED.
  - **The driver's own score:** it is computed with the run context the driver read. The
    independent re-score must use the packet's record.
- **Evidence kinds.**
  - **Admitted runtime:** every capture is `strict-local-u2-v1`, on XPU. A pass also needs
    `evidence_level` `measured`.
  - **Synthetic qualification:** an explicit schema. Every capture is
    `synthetic-v2-screen`, on CPU. It is labelled `SYNTHETIC-QUALIFICATION-ONLY`, with the
    would-be outcome in `synthetic_outcome`.
  - **Anything else:** "unadmitted runtime", which is missing evidence and never exits 3.
- **Finding-level dependencies.**
  - **Each FAIL finding** names the evidence files it rests on: `result.json` and any
    sidecar.
  - **FAIL** needs a finding whose files all verified.
  - **Integrity problems** are reported separately, in `integrity`, and block a pass.
    They hold back only the findings that rest on an affected file, which are moved to
    `fail_findings_on_unverified_evidence`. A problem with the manifest itself holds back
    all findings.
- **CLI:** `u2_text_v2_score.py --evidence-dir DIR --output FILE [--admission-record FILE]
  [--external-file NAME ...]`.
  - **Order of checks:** it first verifies every manifest entry: each file's size and
    SHA256, the artifact list against the manifest, and that `result.json` is listed. A
    manifest entry naming the manifest, the receipt or the marker is invalid.
    It then checks the receipt: its hashes (integrity), then that it is confirmed,
    schema 2, complete in time, unsignalled, not withdrawn, and has possible times that
    `result.json` records (a pass drops to UNRESOLVED; new in revision 3, R2-1).
  - **Files in DIR:** a file outside the manifest is an integrity problem unless it is
    named with `--external-file`. The CLI refuses an output file or admission record
    inside DIR.
  - **Report:** it records `embedded_screen_status`, `embedded_synthetic_outcome`,
    `embedded_status_matches` (status and outcome), `external_files` and `unlisted_files`.
    New in revision 3 (R2-4): the report is written once, with exclusive create, and
    fsynced. An existing report is never replaced. A write that fails leaves no partial
    file, prints the error and exits 2.
  - **Exit codes:** the driver's. An internal error exits 2, and synthetic evidence never
    exits 3.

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
- the tokenizer and renderer, the preflight bundle, the CPU device, the runtime ID and the
  admission record.

**Not exercisable here:**
- `prompt_vocab_size`: the runtime requires it to equal the preflight tokenizer
  vocabulary, and the synthetic bundle has 18 tokens;
- XPU numerics;
- real checkpoint loading and full-verification timing;
- PBS, PALS and the watchdog.

**Results.** On the hashes in section 1. Local CPU with OMP/MKL/OpenBLAS at 2 threads,
Python 3.10.19, torch 2.9.1, pytest 9.0.1. Each run had a fresh `--basetemp` and
`-o tmp_path_retention_policy=failed`, under the resource guard of section 4:

| Run | Result | Time and memory |
|---|---|---|
| revision 3: the two v2 files, `U2_PHASE_B_RESULT` set | 160 passed | 89.6 s (deletion sweep 67.6 s); 2.4 CPU-min; max RSS 0.81 GB; scratch peak 16 MB |

- **The v2 files hold 160 tests:** 52 observer and 108 scorer. Revision 2 had 44 and 79.
- **Not re-run in revision 3:** the 8 v1 files and `test_u2_checkpoint.py`.
  - Their bytes, and everything they import, are unchanged since `21f507a`. This
    branch only adds six files, and nothing outside the two v2 test files imports the v2
    modules.
  - At `21f507a` they passed. Run together with the v2 files, v2 first, the 10 files gave
    732 passed and 107 subtests: 609 from the v1 files, as when run alone in revision 1,
    so there were no order effects. `test_u2_checkpoint.py` gave 111 passed and 2 skipped.
  - Skipping them keeps within the cumulative test budget (section 4). Evaluation can run
    them if it wants them on this revision.
- **The 8 v1 files** are `preflight`, `reference_adapter`, `reference_api`,
  `text_parity_acceptance`, `text_parity_runner`, `text_renderer`, `text_runtime` and
  `text_tokenizer`.
- **One warning:** a `DeprecationWarning` from the locally installed `torch_geometric`, at
  import.
- **The two skipped checkpoint tests** at `21f507a` were
  `test_split_adaptation_changes_only_two_import_ast_nodes` and
  `test_tiny_genuine_pinned_split_cpu_forward_and_weights`. They are opt-in v1
  checkpoint-binder tests.
  - They run only when `U2_PINNED_SOURCE_DIR` is set, and then need an
    `upstream-source-manifest.json` beside the pinned source. That file is not available
    locally, so that file runs with the variable unset.
  - They test code this branch does not change.
- **Not run:** the rest of the 148-file suite. Many of its files load Hugging Face or vLLM
  models, which risks downloads.
- **Phase B archive regression:** checks the archived `result.json` SHA256
  (`407dcd5012f37c9f5d81781c783bf67a4080d83b9c509cfe80af9354d14ff301`) and reproduces all
  four B constants exactly. It skips without the env var. No archive data is committed.

**Scenarios, observer and driver.** Revision 2's additions are marked *new*, and
revision 3's *r3*.
- **The probe:**
  - Each actual generator stops after its first step.
  - The O0 and P0 first forwards match the v1 runner's first calls.
- **Numerical gates:**
  - Same-repetition pairs pass while a cross-repetition pair fails.
  - PRISM self-disagreement fails.
  - Invalid calibration with no observed failure is UNRESOLVED.
  - Nonfinite logits fail on either path.
  - *r3:* Evaluation's R2-3 probe, extended to every gated pair. P0 and P1 are shifted
    by +0.125 and −0.125, so S is 0 and T is 0.04 against a cap of 1.5. H (0.25) and all
    four cross-pairs (0.125) are logits violations that need T.
    - They are FAIL when all files verify.
    - With O0's or O1's logits file unverified, all five are held back: UNRESOLVED.
    - An unverified O1 confidence file holds back none of them.
    - An unverified P0 logits file holds back H, P0–O0 and P0–O1, while P1–O0 and P1–O1
      stay FAIL; an unverified P1 file does the converse.
  - *r3:* violations above the 2B cap (P0 shifted by −1.75) rest on their own pair
    alone: with O1's logits file unverified, H and P0–O0 stay FAIL and only P0–O1 is
    held back.
  - *r3:* the lowest-ranked row of P0 and P1 shifted by 1.25 and 0.625, so H and all four
    cross-pairs violate for both logits and confidence, between T and 2B. Each of the four
    files that set S (O0 and O1, logits and confidence), when unverified, holds back
    exactly its own quantity's five violations; the other quantity's five stay FAIL.
    With both of O1's files unverified, nothing is proved.
- **Hooks and invocation:**
  - A hook added after binding is refused before any forward.
  - A global module hook is recorded and fails.
  - *New:* every recorded hook registry exists in this torch.
  - A second invocation is refused unexecuted.
- **Absent evidence:**
  - Deleting any single recorded field never yields FAIL. More than 600 paths are swept:
    every result, identity, runtime and run-context field, and the nested records of two
    captures and their first calls.
  - Only the redundant copies and `status` leave a pass candidate.
  - *New:* a field deleted from every capture is UNRESOLVED. These are Evaluation's
    probes `position_ids`, `type_ids`, `attention_mask`, `near_tie_margins` and
    `allocator`.
- **Recorded values,** *new*:
  - Each frozen identity: absent is UNRESOLVED, any other value is FAIL; each formatted
    identity is FAIL when malformed.
  - Protocol, dtype, determinism and attention-backend values outside v2.1 fail.
  - Each recomputed diagnostic and each redundant copy fails when altered.
  - A runtime RNG receipt that differs from its capture's fails.
  - An observed binding failure fails. An interrupted, errored or skipped check is
    missing evidence.
  - *r3:* a null selection boundary on every capture, or a null boundary value on one
    capture, is UNRESOLVED. A string, boolean, NaN, infinite or list value, or a record
    that is a list, is FAIL.
- **Admission record,** *new*: no record, an empty record, a non-object, non-JSON, or
  bytes off by one space: UNRESOLVED. A changed commit, tree, job ID, allocation,
  modules, protocol body, addendum or observer hash: FAIL. A record missing a field:
  UNRESOLVED.
- **Evidence kinds,** *new*: the measured runtime ID on CPU is "unadmitted runtime",
  never a pass.
- **Deadlines and signals:**
  - The admission deadline refuses the forward and stops the session.
  - SIGTERM mid-forward keeps partial evidence, finalizes, and scores UNRESOLVED; the
    receipt records the signal.
- **Finalization and the receipt,** *new*:
  - Finalization past `finalize_by` leaves no pass, and a verified FAIL stands. *r3:* the
    receipt records the three times, and evidence written at 3301 s against a 3300 s
    deadline is reported as such.
  - A signal during finalization is deferred, recorded and leaves no pass.
  - An altered, incomplete or absent receipt leaves no pass.
  - A scorer error is UNRESOLVED (exit 2), never FAIL.
  - *r3:* probes at the receipt write, with an injected clock and local signal handlers,
    not PBS or PALS:
    - a clock read past 3300 s at the check after the receipt write withdraws the
      receipt;
    - so does a signal recorded there;
    - the withdrawn receipt is on disk, and neither the marker nor the withdrawal file
      remains;
    - a kill between the receipt write and the check leaves a receipt that still claims
      completion, but also the marker. The re-score is UNRESOLVED, with no integrity
      problem.
- **Re-score and integrity:**
  - An independent CLI re-score reproduces the embedded outcome.
  - *New:* without the admission record nothing binds the launch identities.
  - *New:* an unlisted file is an integrity problem unless it is named as external.
  - Tampered or altered evidence is UNRESOLVED, and its failure findings are reported as
    resting on unverified bytes.
  - *New:* a verified FAIL stands beside unrelated integrity problems.
  - *New:* mask files deleted before or after finalization leave the screen UNRESOLVED.
- **Session-end verification,** *new*: each outcome is recorded: verified, failed,
  errored, skipped past its deadline, skipped on a signal, and interrupted.
- **Driver mechanics:**
  - Stage-clock bounds and origin plausibility; termination deferred once finalizing.
  - View strides and the FP64 sidecar round trip.
  - *r3:* an error in the receipt check after finalization exits 2, never 1, and the
    finalized refusal stands.
- **Refusals:** `execute` writes a finalized, scored result for each refusal. There are
  five cases: code hash, PRISM commit, absent PBS evidence, other allocation, CPU device.
  - Each refusal is checked to have no overwrite or retry, and to refuse partial prior
    evidence. *New:* a stale receipt alone is refused too, and the directory is left
    unchanged. *r3:* so is a stale marker or withdrawal file alone.
  - *New:* an unrecordable hook registry is refused before the checkpoint loads.
  - Output inside an input is refused.

**Scenarios, scorer.**
- **Threshold regimes:** all three: floor, proportional and cap.
- **Exact gates:** every gated pair (H and the four G pairs) passes at exactly T and
  fails one ulp above. This covers both cases, both quantities and each regime: 60 tests.
- **S:** never gated; without S only the 2B cap applies.
- **Calibration and arithmetic:** invalid-calibration rules; FP64 differences from BF16
  values.
- *r3:* **What a violation rests on,** for every gated pair, quantity and case (20
  tests). One proved only with T rests on O0 and O1 as well as its pair; one above the
  cap rests on its pair alone, at either S.
- **Precedence:** FAIL takes precedence only when its evidence verifies.
  - *New:* a failure rests only on the files it names.
- *New:* `load_evidence` verifies every manifest entry and names stray files.
- *New:* the receipt must show completion in time and no signal, field by field. *r3:*
  - schema 2 only: version 1, an extra field such as `completed_s`, or an absent field is
    UNRESOLVED;
  - a withdrawn receipt is UNRESOLVED;
  - negative, non-finite or non-numeric times, and evidence written before finalization
    started or before scoring, are UNRESOLVED (5 tests);
  - the times must be those of `result.json`'s `finalization` record and its last stage
    mark;
  - a receipt is confirmed only once the marker is gone, and an unreadable receipt is
    UNRESOLVED.
- *r3:* **The selection boundary:** exact values pass, null or absent ones are missing,
  and non-numbers or malformed records fail on `result.json`. Wrong numbers fail on the
  candidate file as well. With no boundary (quota 0 or all candidates), only null agrees.
- *r3:* **A report that is not delivered:** an existing report (left unchanged), a failed
  fsync or a missing directory each exit 2 and leave no partial file.
- *New:* every required field is checked against a frozen value or a format.
- **No pass candidate** unless the evidence is measured and complete.
- **Frozen constants** match the fixture (*new:* including its checkpoint block), the
  runtime quota formula and the v1 evaluator.

**Defects found and fixed in revision 2,** besides F1–F5.
1. **A scorer crash would have exited 1, which means FAIL-screen.** Revision 1's CLI had
   no exception guard. It now exits 2, and the driver records an unscored result.
2. **In-memory and serialized results could score differently.** A result holding tuples
   compared unequal to frozen lists. The scorer now round-trips its input through JSON
   first.
3. **Exact comparison turned absence into FAIL.** Comparing a frozen record whole failed
   a record with a missing key. Frozen records are now compared key by key: an absent key
   is missing, and an extra key is FAIL.
4. **Every CLI re-score crashed.** A `dict | set` TypeError was introduced while adding
   the stray-file check. The re-score tests caught it before commit.
5. **Receipt wording.** An absent completion time was reported as "completed at Nones".
6. **A stale receipt was not refused up front.** The output-directory check looked for a
   result, a manifest or evidence, but not a receipt. Finalization would then have failed
   to create its receipt (exclusive create) and exited 2. The stale receipt's hashes
   would not match, so there was no pass and the gap erred safe. The check now refuses
   it.
7. **An untested check.** No test exercised the check that each runtime RNG receipt
   agrees with its capture. One is added.

## 3. Reviews: resolutions

**Review r2,** of revision 2 (`21f507a`):

| Finding | Change | Tests |
|---|---|---|
| R2-1: a precise completion cutoff, checked through receipt publication; receipt chronology validated against the finalization stages; impossible records unresolved; A1 to state the actual guarantee | The cutoff is the confirming check after the receipt write. It reads the clock and the signal record, and on a late time or any signal it withdraws the receipt by an atomic rename. The receipt (schema 2) records when the evidence was durable. The scorer requires its times to be ordered seconds after the job start, at most 3300 s, equal to `result.json`'s `finalization`, with `finalize_start` the last stage mark; otherwise UNRESOLVED. An in-progress marker means unconfirmed. Addendum A1 is reissued with the guarantee and its limits (its section 2) | `test_a_late_check_after_the_receipt_write_withdraws_the_receipt`, `test_a_signal_after_the_receipt_write_withdraws_the_receipt`, `test_a_kill_before_the_check_leaves_the_receipt_unconfirmed`, `test_finalization_past_its_deadline_leaves_no_pass[2,3]`, `test_a_signal_during_finalization_leaves_no_pass`, `test_a_missing_or_altered_receipt_leaves_no_pass`, `test_the_receipt_shows_completion_in_time_and_without_a_signal`, `test_an_impossible_completion_record_is_unresolved` (5 cases: a negative, a non-numeric and an infinite time; evidence written, or scoring done, before finalization started), `test_the_receipt_times_are_those_result_json_records`, `test_a_receipt_is_confirmed_only_once_the_marker_is_gone`, `test_execute_records_a_scored_result_for_each_admission_refusal` (a stale receipt, marker or withdrawal is refused) |
| R2-2: with a selection boundary, finite kth/next/gap compared with the verified confidence values; null UNRESOLVED, wrong FAIL; no-boundary case kept | `check_boundary`: null or absent values UNRESOLVED; non-finite or malformed values FAIL on `result.json` alone; a wrong number FAIL resting on the candidate-confidence file as well; with no boundary only null agrees | `test_null_selection_boundary_values_are_unresolved_and_malformed_ones_fail`, `test_a_selection_boundary_needs_finite_values_equal_to_the_verified_ones` |
| R2-3: calibration dependencies propagated into findings; cap-proved violations distinguished from those needing a verified S/T; tests for unverified O0 and O1 across H and every cross-pair, logits and confidence | Each violation records `between`, `proved_by` (`cap 2B` or `T from S`) and `rests_on`. A `T from S` violation's finding names O0's and O1's files for its quantity as well as its pair's, so either unverified holds it back; a cap violation names its pair's files only. Without S only the cap applies | `test_a_violation_needing_T_rests_on_O0_and_O1_unless_the_cap_proves_it` (20 cases: 5 pairs × 2 quantities × 2 cases), `test_without_S_only_the_2B_cap_applies`, `test_a_violation_needing_T_is_unverified_unless_O0_and_O1_verify` (all 5 pairs, logits), `test_confidence_violations_rest_on_the_confidence_files_that_set_S` (all 5 pairs, both quantities, each of the four S files), `test_a_violation_above_2B_needs_only_its_own_pair` |
| R2-4: report persistence errors handled, no overwrite, operational error, exit 2 | `write_report` creates the report exclusively, fsyncs it and removes a partial file on failure; an existing output is never replaced; any error is printed and exits 2. The driver likewise exits 2, never 1, on an error after finalization | `test_a_report_that_is_not_delivered_is_an_error_never_a_failure` (existing output; failed write), `test_a_receipt_check_error_after_finalization_exits_2_never_1` |

**Review r1,** of revision 1 (`4f43a8a`):

| Finding | Change | Tests |
|---|---|---|
| F1: full per-call schema, nested fields included; every sidecar, masks included, must exist and verify | `CALL_SPEC` and nested layout, context, autocast, allocator, timing and backend specs; masks are one of four verified sidecars; the deletion sweep reaches nested fields | `test_absent_evidence_is_never_scored_as_a_failure`, `test_a_field_absent_from_every_capture_is_unresolved`, `test_deleted_mask_files_leave_the_screen_unresolved`, `test_every_required_field_is_checked_against_a_frozen_value_or_a_format` |
| F2: completion and termination through finalization | receipt written last; signals deferred and recorded while finalizing; late, signalled or receipt-less runs give no pass while a verified FAIL stands; session-end verification bounded and recorded; an output directory holding a stale receipt is refused | `test_finalization_past_its_deadline_leaves_no_pass[2,3]`, `test_a_signal_during_finalization_leaves_no_pass`, `test_a_missing_or_altered_receipt_leaves_no_pass`, `test_session_end_verification_records_each_outcome`, `test_sigterm_mid_forward_keeps_partial_evidence_then_finalizes`, `test_the_receipt_shows_completion_in_time_and_without_a_signal`, `test_execute_records_a_scored_result_for_each_admission_refusal` |
| F3: exact frozen values; launch identities bound to an independent admission record; explicit synthetic schema | `FROZEN_IDENTITIES` (missing gives UNRESOLVED, wrong gives FAIL); formats for the rest; `--admission-record`; driver refusals before load; synthetic schema and the "unadmitted runtime" kind | `test_frozen_identities_absent_are_unresolved_and_other_values_fail`, `test_launch_identities_bind_to_an_independent_admission_record`, `test_recorded_values_outside_the_protocol_fail`, `test_the_measured_runtime_identity_on_cpu_is_not_admitted`, `test_execute_records_a_scored_result_for_each_admission_refusal` |
| F4: finding-level dependencies; a FAIL survives unrelated integrity problems, reported separately | each finding names its files; `split` and `verdict`; separate `integrity` list | `test_a_verified_failure_stands_beside_unrelated_integrity_problems`, `test_tampered_evidence_is_unresolved`, `test_a_failure_rests_only_on_the_files_it_names`, `test_load_evidence_verifies_every_manifest_entry_and_names_strays` |
| F5: diagnostics recomputed or required; redundant copies optional but matching | diagnostics required and recomputed (confidence to 1e-10); copies checked when present | `test_recorded_values_outside_the_protocol_fail` (six diagnostics, six copies and a runtime RNG receipt); the deletion sweep, whose non-gating set is exactly the copies and `status` |

**Rulings applied.**
1. **Absence is UNRESOLVED.** This applies everywhere, including the receipt and the
   admission record.
2. **No blanket integrity override.** The verdict depends on individual findings (F4).
3. **No optional-field list.** Every evidence field is required. The only fields whose
   deletion leaves a pass candidate are the redundant copies, which must agree when
   present, and the top-level `status`.
4. **Unlisted files are integrity problems** unless they are identified as external
   logs. The launch packet names the job script's `stdout.log`, `stderr.log` and
   `exit-status.json` (addendum, section 4).
5. **Capture-label request IDs are kept,** for example `short_final_block-O0`.

**Evaluation's probe script.** `reproduce_review_findings.py` was not re-run. It reads
revision 1's traces, and it calls the one-argument `synthetic_result` that revision 2
replaced. Adapting it would make it builder code. Each probe has a test on the revision-2
code:

| Probe | Test | Now |
|---|---|---|
| `delete_all_*` (five fields) | `test_a_field_absent_from_every_capture_is_unresolved` | UNRESOLVED |
| `identity_*` | `test_frozen_identities_absent_are_unresolved_and_other_values_fail` | absent: UNRESOLVED; other: FAIL |
| `changed_determinism` | `test_recorded_values_outside_the_protocol_fail` | FAIL |
| `verified_structural_failure`, `same_failure_unrelated_integrity_problem` | `test_a_verified_failure_stands_beside_unrelated_integrity_problems` | FAIL, with the integrity problems listed |
| `finalized_and_rescored_without_mask_files` | `test_deleted_mask_files_leave_the_screen_unresolved` | UNRESOLVED |
| late finalize | `test_finalization_past_its_deadline_leaves_no_pass` | no pass; a verified FAIL stands |
| TERM during finalize | `test_a_signal_during_finalization_leaves_no_pass` | no pass |

**Informational fields.** Review r2 accepted leaving them ungated, provided the
authoritative substitutes stay mandatory; they do. Revision 3 now checks one of the nine,
`finalization`, against the receipt (R2-1). The eight that remain informational:
- top level: `schema_version`, `complete`, `status`, `independent_acceptance`,
  `screen_score`. The CLI compares the embedded score with its own and reports the result.
- runtime: `torch_num_threads`, `deadline_origin_epoch_s`.
- capture: `generator_returned`. It is written only when a generator returned without the
  probe stop, a path that already fails `probe_complete`.

**Known limits.**
- **The signal window.** A first signal in the few instructions before `finalize` starts
  deferring signals aborts finalization. That leaves no result or receipt, so the outcome
  is UNRESOLVED (addendum, section 2). Review r2 accepted this as a disclosed limitation
  that errs toward no outcome, never toward a pass.
- **A non-finite value in `result.json`.** `write_durable` refuses NaN and infinity
  (`allow_nan=False`). If any recorded value is non-finite, for example a diagnostic
  derived from non-finite logits, finalization stops with the in-progress marker present
  and no receipt; the driver exits 2 and the outcome is UNRESOLVED rather than FAIL. The
  gated tensors are sidecars and are not affected. The synthetic non-finite-logits test
  scores the session in memory and does not exercise this write. This predates revision 3
  and errs toward no outcome, never toward a pass.
- **What the synthetic tests cannot reach:** XPU numerics, checkpoint loading, PBS, PALS
  and the real watchdog. They are qualification only.

## 4. Runtime and storage account

**Phase B timings.** Job 9085615 ran the v1 driver over 24 paths.
- **Source:** file times in its archived remote inventory, at 1 s resolution.
- **Zero point:** 04:43:38Z, when `results/` was modified as the output directory was
  created, seconds after the job started.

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
| finalize: hash ≈ 20 MB, recompute, score, write | ≤ 15 s | allocation; 0.12 s for the synthetic session on CPU |
| **total** | **≈ 925–970 s (15.4–16.2 min)** | 26–27% of 3600 s; 0.26–0.27 of 1.0 node-hour |

- This is an estimate, not a bound. Setup includes checkpoint loading from Lustre and can
  vary between jobs.
- Under v1's schedule (setup ≤ 900 s), Phase B's measured 864 s would have left 36 s (4%).
  The addendum's setup deadline is 2100 s.

**Storage.** Measured on revision 2. Revision 3 changes only the receipt, now schema 2,
and adds an in-progress marker that is removed on completion. A withdrawal replaces the
receipt rather than adding a file.

| Item | Bytes | Basis |
|---|---|---|
| BF16 raw logits, 8 files | 7,544,832 | exact: 4 × (4 + 2) rows × 157,184 × 2 B. Matches the synthetic run and Phase B's 628,736 B empty_user first-block file |
| traces, events, masks, FP64 confidence (40 files) | 153,730 | measured synthetic; the records are the same size as real ones |
| `result.json` | ≈ 12.6 MB | 194,068 B synthetic + Phase B's identity block re-serialized (12,409,213 B) + its 13,764 B runtime block. The identity block is mostly the model binding provenance (6.0 MB) and the strict-load report (4.2 MB, which the provenance also contains, as in v1) |
| `artifact-manifest.json` | 8,949 | measured synthetic |
| `finalization-receipt.json` | ≈ 424 | schema 2, computed from its fields; schema 1 measured 370 |
| session journal, job logs, exit status | < 0.1 MB | not exercised synthetically |
| **total retained** | **≈ 20.4 MB** | ≈ 8% of 256 MiB; no checkpoint copy, no other scratch |

**Resources: the cumulative offline ledger.** Local CPU only, at most 2 threads, one
process at a time. No accelerator, weights, downloads or installs, and no model forward
other than the synthetic model's. The limits are cumulative across revisions: 30 min wall,
60 CPU-min, 1 GiB scratch.

| Entry | Wall | CPU | Basis |
|---|---|---|---|
| builder, revision 1 | 660 s | 900 s | estimate: the rest of the reported ≈ 17 min after revision 2's measured 6.0 min; CPU is revision 1's stated upper bound |
| builder, revision 2 | 360 s | 522 s | measured runs |
| Evaluation, review r1 qualification | 21.46 s | 33.52 s | as restated in review r2 |
| Evaluation, review r2 qualification | 86.64 s | 134.94 s | review r2 |
| builder, revision 3: four guarded runs | 204.2 s | 323.7 s | measured: a targeted run (21.4 s, 32.2 CPU-s); a full v2 run (90.0 s, 144.0 CPU-s) before the R2-3 every-pair extension; that extension's targeted run (2.8 s, 3.6 CPU-s); the final run of section 2 (90.0 s, 144.0 CPU-s) |
| **cumulative** | **1332.3 s (22 min 12 s)** | **1914.2 s (31.9 CPU-min)** | revision 1's share is an estimate, so this is too |

- **Left:** 467.7 s wall and 28.1 CPU-min. The builder stopped with 240 s of wall in
  reserve for Evaluation's re-qualification; one full run of the two v2 files takes
  about 90 s and 2.4 CPU-min.
- **Enforcement in revision 3.** Every run went through a builder-side guard script, kept
  outside the repository. Before starting, it refused a run that the ledger could not
  afford, keeping the reserve. Each run got:
  - a fresh `--basetemp` and `TMPDIR` inside the scratch area;
  - `-o tmp_path_retention_policy=failed`, so pytest deletes each passing test's
    directory;
  - a poll of the scratch area every 0.25 s, with the process group killed at 900 MiB
    or at the wall allowance;
  - deletion of its directory afterwards, and its measured wall, CPU (the guard's own
    included), memory and scratch appended to the ledger.

  No run was killed. The peak scratch was 23 MB, and 16 MB in the final run.
- **Earlier scratch overruns stand as recorded.** In revisions 1 and 2, pytest kept each
  run's temporary directories in the scratch area. They reached about 1.6 GB in
  revision 1, and with revision 2's peak about 2.9 GB was on disk. Revision 1's
  "Scratch: under 10 MB" was wrong. Review r2 recorded these as a material deviation.
- **For reproduction:** without the retention policy, one full run of the 10 files wrote
  about 0.9 GiB of temporary files, about 0.7 GB of it from the v1 tests. Give each run
  a fresh `--basetemp` and delete it afterwards.

## 5. Operations

The schedule, completion receipt, resource accounting, launch template, exit statuses and
open launch items are in `U2_TEXT_V2_ADDENDUM.md`. It is versioned separately and binds
nothing until it is posted and named in the admission record.

**Reproducing the tests.** The U2 loaders refuse symlinked inputs, so use a
symlink-free source path. On macOS that means `/private/tmp/...` rather than `/tmp/...`.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
U2_PINNED_SOURCE_DIR=<pinned 70f21c1 source copy> \
U2_PHASE_B_RESULT=<archived Phase B full-01/result.json> \
python -I -B -m pytest tests/test_u2_text_v2_observer.py tests/test_u2_text_v2_scorer.py \
    -q -p no:cacheprovider -o tmp_path_retention_policy=failed \
    --basetemp <new empty directory, deleted afterwards>
```
