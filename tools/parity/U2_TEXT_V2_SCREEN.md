# U2 BF16 first-step screen (protocol v2.1): qualification, runtime account, operations

**Status.** Candidate package, revision 5, for Evaluation's re-review and a new v2.1
freeze.
- **Review r4** of revision 4 (`41a2821`), on 2026-12-27, requested changes, findings
  R4-1 to R4-3, and froze nothing. Revision 5 fixes the three, in the driver and the
  scorer. The operational addendum is reissued a third time, with the new hashes only.
- **Revision 3** (`152c4c7`) was frozen by Evaluation on 2026-12-23. Revisions 4 and 5
  change the driver and the scorer, so that freeze does not cover them.
- **Copilot's review** of revision 3, on PR #13, made 16 comments. Revision 4 resolved 14
  of them and answered two without a change. Review r4 found two of the 14 incomplete
  (`1164`, `1645`) and asked for one of the two (`471`); these are R4-3, R4-2 and R4-1.
- **Review r2** of revision 2 (`21f507a`) requested changes, findings R2-1 to R2-4, and
  did not adopt addendum A1.
- **Review r1** of revision 1 (`4f43a8a`) requested changes, findings F1–F5.
- **Section 3** maps each finding to its change and tests.

This is not a result. It awards no acceptance, freezes nothing and authorizes no job;
neither the driver nor the scorer can self-award acceptance.

**Builder.** A Claude Code session acting for the board user, in an isolated clone on
branch `u2-v2-first-step-screen`. The builder is not the reviewer. The branch is on the
fork as PR #13, open and not merged, with revisions 1 to 4. Revision 5 is committed on
the branch in the clone; pushing it to the fork is a separate board decision. Nothing is
merged.

**Base.** Fork main `be18440a0737fd72ca44107c504a6c8e0e900f89` (tree
`0b70373519440cd2866502268bf9f5cd240e3af4`).
- Additive only: this file, the operational addendum draft and the four files in
  section 1.
- No tracked file is modified.

## 1. Package

| File | SHA256 | Lines |
|---|---|---|
| `tools/parity/u2_text_v2.py` (observer, driver) | `df24c23dd74b76042496392705d8a8fae12538889f09a5a3585dcf631616024d` | 1336 |
| `tools/parity/u2_text_v2_score.py` (scorer) | `7391787d6f98dc45a68881fe35bf7cfd5aa2f4fba804aedc28b0db922eea6ef1` | 2341 |
| `tests/test_u2_text_v2_observer.py` | `0718df2da48fa27398b76ec7f3ad317fde170b7ff951b281b43b198578404197` | 1875 |
| `tests/test_u2_text_v2_scorer.py` (unchanged in revision 5) | `403c0e93d4b3cf02224254354eb1d9094334f83c790b2e51de7a0bed6b1ff1ad` | 768 |
| `tools/parity/U2_TEXT_V2_ADDENDUM.md` (operational addendum, draft A1, third reissue) | `5188e60fa503372cab9e18a215c8bb14062d1ec081f19e0f2c5337de7fe66dc0` | 276 |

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
- **Unavailable inputs are missing evidence** (new in revision 4). These refusals are
  `EvidenceError`s, so UNRESOLVED (exit 2); revision 3 recorded them as driver failures,
  so FAIL:
  - a run context that is not a well-formed JSON object;
  - staging that cannot be judged: an artifact root that is not a directory, a manifest
    that is not a regular file, or a file the trusted manifest lists that is absent.
    `verify_staged` checks this only after `verify_manifest` has refused.
  - New in revision 5 (R4-3): the absence decides only where it explains the refusal
    itself. That is a refused root or manifest, a listed file absent where verification
    reached it, or a checkpoint file set that lacks listed files and holds no other.
    `verify_manifest` stops at its first refusal, so a file it never reached is
    unjudged. In particular, a changed checkpoint file beside an absent one stays
    UNRESOLVED, because the file set is compared before any file is hashed. Revision 4
    let any absence decide, even over a refusal it did not explain.

  A staged input observed to differ is still a driver failure, so FAIL: a different
  manifest SHA256, checkpoint identity, unlisted file or file hash. New in revision 5:
  this holds beside absent staging too. The refusal is raised as `StagingRefused`, a
  `CheckpointError`, and the absent staging is recorded as a second failure reason, so
  the result shows both. Observed allocation and binding mismatches are unchanged.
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

  New in revision 4: each evidence file is fsynced as it is hashed for the manifest,
  before `result.json` is written. v1's writers sync only the events journals; they close
  the logits, mask and confidence files and the traces unsynced. Before this, a confirmed
  receipt could name evidence that a node failure loses. A failed sync raises, which
  leaves the marker and no `result.json` or receipt.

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
  - New in revision 4: this now also holds for a null forward record and a null capture,
    which were FAIL, and for a null `schedule` or `stage_times`, which went unflagged.
  - A capture label or RNG-receipt label that is not text is FAIL; revision 3 crashed on
    one that was a list or an object.
  - New in revision 5: this also holds for a null RNG-receipt copy (R4-2), and for an
    autocast mode the driver could not observe (R4-1), below.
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
  - New in revision 4: every copy is checked, in order. First its label, then the format
    and frozen seed that a capture's receipt must have, then agreement with its capture.
    A copy that lacks a field is UNRESOLVED.
  - A contradicting copy is FAIL even where another copy with the same label agrees, and
    a copy for no capture still needs the frozen seed and format.
  - Revision 3 compared copies on shared fields only, and the last copy with a label hid
    the others.
  - New in revision 5 (R4-2): a null copy is unrecorded, so UNRESOLVED, and the copies
    after it are still checked. A copy that is neither null nor a record is FAIL.
    Revision 4 failed the whole list for one null copy.
- **The autocast mode must be observed** (new in revision 5, R4-1). This covers each
  call's `model_entry.autocast` and the autocast record in each capture's
  `context_before` and `context_after`.
  - **The `unavailable` form.** The driver writes it when torch cannot report the state:
    the device type and the query's error. The form passes its format check, and the
    error stays in the evidence and in the per-execution record as a diagnostic. The mode
    itself is missing evidence, so UNRESOLVED, whether one capture has the form or all
    of them.
  - **Comparison between executions** uses only the observed mode fields, `device_type`,
    `enabled` and `dtype`. A reason text is never compared as a mode. An observed
    `enabled` or `dtype` that differs is FAIL, beside an unavailable record or not.
  - **Revision 4** accepted the form as a recorded mode, which left a pass candidate.
    It also compared the error texts: two unavailable records with different texts were
    FAIL.
- **The PRISM control receipt's runtime identity** (new in revision 4) is checked field by
  field against the six `RuntimeIdentity` fields, the same specification as the bound
  identity at the start.
  - An absent or null field is UNRESOLVED.
  - A malformed field, a field outside the identity, or a value that differs from the
    bound identity is FAIL.
  - Revision 3 compared shared fields only, so an empty identity was accepted.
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
  - **The copy in `run_context.values`** (new in revision 4) is compared with the record
    field by field, at every depth, and null-aware.
    - A field only the copy has, or a value where the record has null, is FAIL, and the
      finding names the fields.
    - A field the copy lacks, or leaves null, is UNRESOLVED.
    - Revision 3 skipped nulls, so a null job ID in the copy was not flagged.
  - **Must equal the record (FAIL otherwise):** the ten admitted identities, the three
    admitted runtime fields, and the observed allocation (job ID and modules).
  - **No record, or an unreadable one:** UNRESOLVED. New in revision 4: an unreadable
    record (absent, a directory or over 8 MiB) no longer stops the CLI before scoring.
    The evidence is scored, `admission record unreadable: <error type>` is recorded as
    missing, and a verified FAIL stands.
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
  - **The report lists the files** (new in revision 4). `fail_evidence`, at the top level
    and in each case, gives every failure finding with its sorted files and whether all
    of them verified. The `fail` and `fail_findings_on_unverified_evidence` text lists
    are unchanged.
- **CLI:** `u2_text_v2_score.py --evidence-dir DIR --output FILE [--admission-record FILE]
  [--external-file NAME ...]`.
  - **Order of checks:** it first verifies every manifest entry: each file's size and
    SHA256, the artifact list against the manifest, and that `result.json` is listed. A
    manifest entry naming the manifest, the receipt or the marker is invalid.
    It then checks the receipt: its hashes (integrity), then that it is confirmed,
    schema 2, complete in time, unsignalled, not withdrawn, and has possible times that
    `result.json` records (a pass drops to UNRESOLVED; new in revision 3, R2-1).
  - **New in revision 4,** two of these checks:
    - An entry in `result.json`'s artifact list without a text `relative_path`, or one
      repeating a name, is the integrity problem `artifact list mismatch: result.json:
      invalid entry …`. Every finding rests on `result.json`, so all are held back.
      Revision 3 crashed on a name that was a list or an object.
    - A hash the receipt does not record, or records as null, is a completion problem: no
      pass, but no integrity problem, so a verified FAIL stands. Revision 3 reported it
      as a mismatch, an integrity problem that held back every finding. A recorded hash
      that differs is still an integrity problem.
  - **Files in DIR:** a file outside the manifest is an integrity problem unless it is
    named with `--external-file`. The CLI refuses an output file or admission record
    inside DIR.
  - **Report:** it records `embedded_screen_status`, `embedded_synthetic_outcome`,
    `embedded_status_matches` (status and outcome), `external_files` and `unlisted_files`.
    New in revision 3 (R2-4): the report is written once, with exclusive create, and
    fsynced. An existing report is never replaced. A write that fails leaves no partial
    file, prints the error and exits 2. New in revision 4: the report's directory is
    fsynced too, inside the same cleanup, so its new entry is durable before the CLI
    exits. A failed directory sync removes the report and exits 2.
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

**Results.** Revision 5's run is on the hashes in section 1, and the earlier rows on
their revisions'. Local CPU with OMP/MKL/OpenBLAS at 2 threads, Python 3.10.19, torch
2.9.1, pytest 9.0.1. Each run had a fresh `--basetemp` and
`-o tmp_path_retention_policy=failed`, under the resource guard of section 4:

| Run | Result | Time and memory |
|---|---|---|
| revision 5: the two v2 files, `U2_PHASE_B_RESULT` set | 174 passed, none skipped | 97.1 s (deletion sweep 70.3 s); 2.6 CPU-min; max RSS 0.64 GB; scratch growth 16 MB (section 4) |
| revision 4: the two v2 files, `U2_PHASE_B_RESULT` set | 170 passed, none skipped | 96.2 s (deletion sweep 71.3 s); 2.6 CPU-min; max RSS 0.63 GB; scratch growth 16 MB |
| revision 3: the two v2 files, `U2_PHASE_B_RESULT` set | 160 passed | 89.6 s (deletion sweep 67.6 s); 2.4 CPU-min; max RSS 0.81 GB; scratch peak 16 MB |

- **The v2 files hold 174 tests:** 60 observer and 114 scorer. Revision 4 had 56 and 114,
  revision 3 had 52 and 108, and revision 2 had 44 and 79.
- **Negative control, revision 5.** The 4 new tests were run against revision 4's code
  (`41a2821`) with revision 5's test files, and all 4 failed (1.8 s).
  - **Three failed on the defect they target.** One null RNG receipt was FAIL, not
    UNRESOLVED. An unavailable autocast record on one capture left a pass candidate.
    Through `execute`, a source file observed to differ beside an absent one was
    recorded as unavailable staging, exit 2 rather than 1.
  - **One failed because it uses `StagingRefused`,** which revision 5 adds.
- **Negative control, revision 4.** The 10 tests revision 4 added were run against
  revision 3's code (`152c4c7`) with revision 4's test files, and all 10 failed (1.0 s).
  - **Seven failed on the defect they target:** an unhashable artifact name (a
    `TypeError`); an unrecorded receipt hash reported as a mismatch; the CLI stopping
    with exit 2 on an absent admission record; a null run-context copy unflagged; a null
    forward record scored FAIL; evidence files not synced; and a malformed run context
    recorded as a driver failure, exit 1.
  - **Three failed because they call functions revision 4 adds:** `fail_evidence`,
    `sync_directory` and `verify_staged`.
- **Lint.** `ruff check` and `ruff format --check` pass on the four Python files. mypy
  was not run: the project configures it for `src/` only, which this branch does not
  change.
- **Not re-run in revisions 3 to 5:** the 8 v1 files and `test_u2_checkpoint.py`.
  - Their bytes, and everything they import, are unchanged since `21f507a`. This
    branch only adds six files, and nothing outside the two v2 test files imports the v2
    modules. Revision 4's driver imports one more name, `VerifiedFiles`, from the
    unchanged `src/backends/u2_checkpoint.py`; revision 5 adds no import.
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

**Scenarios, observer and driver.** Revision 2's additions are marked *new*, revision
3's *r3*, revision 4's *r4* and revision 5's *r5*.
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
  - *r4:* each of these is UNRESOLVED:
    - a null forward record, capture, `schedule`, `stage_times` or RNG-receipt label;
    - an RNG receipt holding only its label, or with a null seed;
    - a PRISM receipt identity that is empty or lacks `vocab_size`.
  - *r4:* each of these is FAIL:
    - a forward record that is the string `"x"`;
    - a capture or RNG-receipt label that is a list;
    - a contradicting RNG receipt ahead of the agreeing one;
    - an extra RNG receipt, for no capture, with seed 7;
    - a PRISM receipt identity with an extra field, or one that is a string.
  - *r5:* a null RNG receipt copy is UNRESOLVED, and is reported with the capture left
    without a copy. The other copies are still checked. Beside the null copy, each of
    these is FAIL: a contradicting copy, a copy that is a string, an extra copy with
    seed 7, or a session dtype outside v2.1. A copy that is a string with no null copy
    is FAIL too.
  - *r5:* an autocast record in the `unavailable` form is UNRESOLVED. The cases: one
    call; all eight calls with the same error text; all eight with different texts; and
    the context records of every capture. Each of these is FAIL: an observed `enabled`
    or `dtype` that differs; an observed `dtype` that differs beside one unavailable
    record; a session dtype outside v2.1 beside one or eight unavailable records.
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
  - *r4:* every evidence file is fsynced as it is hashed. With that sync failing,
    finalization raises and leaves the marker, with no `result.json` and no receipt.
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
  - *r4:* staging, on a synthetic two-file checkpoint.
    - A complete staging verifies.
    - These are an `EvidenceError`: an absent manifest; an absent root; a listed file
      absent while another file differs; a listed source file absent.
    - These are a `CheckpointError`: a different manifest SHA256, an unlisted file, a
      changed file.
  - *r4:* through `execute`, each recorded and scored:
    - a malformed run context: UNRESOLVED, exit 2;
    - an absent source manifest: UNRESOLVED, exit 2;
    - a different source manifest: FAIL, exit 1.
  - *r5:* an observed difference beside absent staging. The inputs are the synthetic
    two-file checkpoint and the six pinned source files, staged at one byte each so
    none verifies.
    - These are a `StagingRefused`, so FAIL, carrying the absent staging. A changed
      source file that verification reached before the absent `README.md`. An unlisted
      checkpoint file, or a directory in place of `config.json`, beside an absent
      `model.safetensors`.
    - This is an `EvidenceError`: the absent `README.md` listed first, so verification
      stops there, before any changed file.
  - *r5:* through `execute`, the changed source file beside the absent one is FAIL,
    exit 1. `StagingRefused` is the driver failure, and the absent staging is the second
    failure reason, which the embedded score lists as missing.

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
- *r4:* **The report's directory** is synced after the report. A failed directory sync
  exits 2 and leaves no report.
- *r4:* **What each failure rests on:** `fail_evidence` lists each failure with its files
  and whether they verified, at the top level and in each case. A finding held back by a
  receipt mismatch is listed as unverified, and an unscored result lists none.
- *r4:* **The artifact list:** an entry whose `relative_path` is a list or an object, an
  entry that is a string, or a repeated entry is one integrity problem on `result.json`,
  not a crash, and it holds a FAIL back as UNRESOLVED.
- *r4:* **An unrecorded receipt hash** (null or absent, for either file) is a completion
  problem, not an integrity problem; a recorded hash that differs is still a mismatch.
  Through the CLI, a FAIL stands beside it, with exit 1.
- *r4:* **An unreadable admission record** (absent, a directory, or over 8 MiB): the
  evidence is still scored, a FAIL stands with exit 1, and the reason is recorded.
- *r4:* **The run-context copy:** a null, missing or partial value is UNRESOLVED. A
  different or extra value is FAIL, with one finding naming the fields.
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

**Review r4,** of revision 4 (`41a2821`), on 2026-12-27. Line numbers are at `41a2821`.

| Finding | Change | Tests |
|---|---|---|
| R4-1 (scorer lines 494–497, 941, 1292–1294, 1597–1609): an autocast record in the `unavailable` form, on one capture or on all eight, left a pass candidate; two with different error texts were FAIL on the texts. Record the mode as missing and keep the reason as a diagnostic; never compare a reason as a mode; observed contradictions stay FAIL. This rules Copilot's `471` blocking | `check_autocast` checks the form, then records a mode with an unobserved field (`AUTOCAST_MODE`: `device_type`, `enabled`, `dtype`) as missing, so UNRESOLVED. This applies to each call's `model_entry` and to the context records. The reason stays in the evidence and in the per-execution record. `comparable_inputs` compares only the observed mode fields, so a reason text is never compared; an observed field that differs is FAIL | `test_an_unavailable_autocast_mode_is_unresolved_and_its_reason_never_compared`: one call; all eight with the same text, or with different texts; every context record; five FAIL controls |
| R4-2 (scorer lines 1685–1688): one null entry in `seed_and_rng_state_hashes` made the whole list malformed, so FAIL. Treat it as missing, check the other entries, and keep FAIL for a malformed or contradicting entry | `check_runtime` checks each entry in turn. A null entry is unrecorded, so UNRESOLVED, and the check goes on to the next. An entry that is neither null nor a record is FAIL. A capture left without a copy is reported as missing. A value that is not a list is still FAIL | `test_a_null_runtime_rng_receipt_is_unresolved_and_the_others_still_checked`: a null entry alone; beside it, a contradicting entry, an entry that is a string, an extra entry with seed 7, or a session dtype outside v2.1, each FAIL |
| R4-3 (driver lines 746–761, 1225–1229; `u2_checkpoint.py` lines 280–319): absent staging discarded an observed refusal. A changed source file reached ahead of an absent one, or an extra checkpoint file beside an absent one, became UNRESOLVED. Keep the observed failure and record the absence separately; missing-only staging stays UNRESOLVED; classify the actual refusal | `unstaged` returns the `Absence` it finds, with the refusals that absence alone explains: a refused root or manifest; `missing or invalid artifact` for an absent listed file; for a checkpoint, a file set that lacks listed files and holds no other. Only an explained refusal is an `EvidenceError`. Any other is `StagingRefused`, a `CheckpointError`, so FAIL. It carries the absence, which `run_admitted` records as a second failure reason | `test_a_refusal_absent_staging_does_not_explain_stays_a_failure`: the changed source file listed ahead of the absent `README.md`, and behind it; an extra file, or a directory in place of `config.json`, beside an absent `model.safetensors`. `test_execute_records_an_observed_refusal_beside_absent_staging_as_fail`. `test_unavailable_staging_is_missing_evidence_and_a_different_input_fails` still shows missing-only staging UNRESOLVED |

Notes on review r4:
- **A changed checkpoint file beside an absent one stays UNRESOLVED,** as review r4
  expects. `verify_manifest` compares the checkpoint's file set before it hashes any file,
  so the changed file is never observed. A changed source file listed after an absent one
  is likewise never reached.
- **Non-blocking follow-ups.** The shared-field wording about comment `471` is corrected
  below. The runtime-estimate and receipt-cutoff limits are kept (section 4, and the
  addendum, section 2). No stage-journal schema is proposed.
- **Review r4's other findings:** the A1 second reissue was not adopted, because its
  hashes name revision 4; the third reissue carries revision 5's. Stage order and
  `path_end` were ruled non-blocking.

**Copilot's review of revision 3** (`152c4c7`), on PR #13: 16 inline comments. Each is
named by its file and line at `152c4c7`. Revision 4 resolved fourteen, as below. Review r4
found two of these incomplete, `1164` and `1645`; revision 5 completes them as R4-3 and
R4-2 (above).

| Finding | Change | Tests |
|---|---|---|
| `u2_text_v2.py:1164`: every `CheckpointError` is a driver failure, so FAIL, including an unparseable run context or an absent artifact root or manifest | `read_context` raises `EvidenceError` for a run context that is not a well-formed JSON object. `verify_staged` wraps both `verify_manifest` calls: when one refuses, `unstaged` looks again, and an artifact root that is not a directory, a manifest that is not a regular file or an absent listed file is an `EvidenceError`, so UNRESOLVED. Otherwise the `CheckpointError` stands: a different manifest SHA256, identity, unlisted file or file hash is FAIL | `test_unavailable_staging_is_missing_evidence_and_a_different_input_fails`, `test_execute_records_unavailable_staging_as_unresolved` |
| `u2_text_v2.py:747`: the v1 writers do not fsync the logits, masks, confidence files or traces, so a confirmed receipt could name evidence a crash loses | `artifact_records` fsyncs each evidence file as it hashes it, before `result.json` is written. A failed sync raises, leaving the marker and no receipt | `test_each_evidence_file_is_synced_before_the_receipt_names_it` |
| `u2_text_v2_score.py:1057`: a null entry in `calls` is FAIL | A null forward record is missing evidence; a non-null record of the wrong form is still FAIL | `test_null_records_are_unresolved_and_malformed_labels_fail` |
| `u2_text_v2_score.py:1274`: an empty or partial PRISM receipt identity passes, since only shared keys are compared | The identity is checked field by field against the six `RuntimeIdentity` fields (`RUNTIME_IDENTITY_SPEC`, shared with the start identity): absent is UNRESOLVED; malformed, extra or differing is FAIL | the same test |
| `u2_text_v2_score.py:1645`: RNG receipt copies are compared on shared fields only; a list label crashes the re-score | Each copy is checked in order: its label first (null UNRESOLVED, not text FAIL), then `check_rng`'s format and frozen seed, then agreement with its capture. A copy for no capture is still checked, and a later copy no longer hides an earlier one | the same test |
| `u2_text_v2_score.py:1677`: a null capture is FAIL | A null capture is missing evidence; a non-null capture that is not a record is still FAIL | the same test |
| `u2_text_v2_score.py:1682`: a capture label that is a list or an object crashes the scorer | A label that is not text is FAIL, checked before it is used as a key | the same test |
| `u2_text_v2_score.py:1742`: a null `schedule` or `stage_times` passes | Each is missing evidence when null | the same test |
| `u2_text_v2_score.py:1799`: null values in the run-context copy are accepted | `_copy_differences` compares the copy with the admission record recursively and null-aware: a field only the copy has, or a value where the record has null, is FAIL, naming the fields; a field the copy lacks or leaves null is UNRESOLVED | `test_a_null_or_partial_run_context_copy_is_incomplete_never_a_match` |
| `u2_text_v2_score.py:1929`: the report lists finding texts only, not the files each rests on | `fail_evidence`, at the top level and in each case: each failure finding, its sorted files and whether all of them verified. The text lists are kept | `test_each_failure_lists_the_files_it_rests_on` |
| `u2_text_v2_score.py:2002`: an artifact-list name that is a list or an object crashes `load_evidence` | Each entry is checked before it is a key. One without a text name, or a repeated one, is an integrity problem on `result.json` | `test_an_invalid_artifact_list_entry_is_an_integrity_problem_not_a_crash` |
| `u2_text_v2_score.py:2038`: an absent or null receipt hash is an integrity mismatch, which holds back a verified FAIL | An unrecorded hash is a completion problem; only a recorded hash that differs is an integrity problem | `test_an_unrecorded_receipt_hash_is_incomplete_never_a_mismatch` |
| `u2_text_v2_score.py:2155`: the report's directory entry is not fsynced | `write_report` fsyncs the directory inside the same cleanup: a failed sync removes the report and exits 2 | `test_a_report_is_delivered_only_once_its_directory_entry_is_synced` |
| `u2_text_v2_score.py:2172`: an absent or unreadable `--admission-record` stops the CLI before scoring, with no report | An unreadable record is unavailable: the evidence is scored, the reason is recorded as missing, and a verified FAIL stands | `test_an_unreadable_admission_record_is_unavailable_and_the_evidence_still_scored` |

**Not changed in revision 4,** two comments. Either would change the frozen evidence rule,
so each was left for Evaluation to request. Review r4 ruled `471` blocking, adopted in
revision 5 as R4-1, and `1754` non-blocking, so it stays unchanged:
- **`u2_text_v2_score.py:471`: treat the autocast `unavailable` form as missing.**
  Adopted in revision 5 (R4-1). Revision 4 kept the form as a recorded mode. It was part
  of the evidence rule reviewed in revisions 1 to 3. Also, the local torch 2.9.1 answers
  both queries the driver makes, `torch.is_autocast_enabled("xpu")` and
  `torch.get_autocast_dtype("xpu")`, without an XPU. Review r4 ruled that an expected
  answer cannot stand for a query that failed.
  - **A correction.** Revision 4's report said the comparison between paths compares only
    the fields both records have, here `device_type`. That was wrong where both records
    are unavailable. They also share the `unavailable` field, so two different error
    texts were FAIL, as review r4 reproduced.
- **`u2_text_v2_score.py:1754`: check the stage order and the `path_end` marks.** Not
  changed; review r4 ruled it non-blocking. The scorer checks the addendum's stage rule
  (its section 1): each required stage recorded,
  times not decreasing, each stage within its deadline, every path admitted before
  2700 s. It also requires the `path_start` marks to name the captures, in order.
  Neither the protocol nor the addendum defines a stage order or a `path_end` rule. The
  reviewed driver writes the journal in program order, and each path's evidence is its
  capture, whose labels, order and count `check_session` checks.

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
- **One Copilot comment not adopted** (above): the stage journal's order and `path_end`
  marks are not checked. Review r4 ruled this non-blocking, since neither v2.1 nor the
  addendum defines such a rule. A stricter journal rule would be a separate proposal.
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
- Revision 4 adds one fsync per evidence file to finalization: the 48 capture files and
  the session journal, about 7.7 MB in all. This is not measured on Aurora's storage, and
  the 15 s finalize allocation was not re-derived for it.
- Revision 5 adds no stage and no write. Its changes are in how refusals and two
  evidence records are classified.

**Storage.** Measured on revision 2. Revision 3 changes only the receipt, now schema 2,
and adds an in-progress marker that is removed on completion. A withdrawal replaces the
receipt rather than adding a file. Revision 4 adds no file; the embedded score's
`fail_evidence` adds one short entry per failure finding to `result.json`. Revision 5
adds no file either. A refusal beside absent staging adds one short failure reason to
`result.json`.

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
other than the synthetic model's. The limits are cumulative across revisions: 35 min wall,
60 CPU-min, 1 GiB scratch. The wall limit was 30 min until 2026-12-27, when the board
raised it to 35 min (2100 s) for revision 5's qualification. The CPU and scratch limits
are unchanged.

| Entry | Wall | CPU | Basis |
|---|---|---|---|
| builder, revision 1 | 660 s | 900 s | estimate: the rest of the reported ≈ 17 min after revision 2's measured 6.0 min; CPU is revision 1's stated upper bound |
| builder, revision 2 | 360 s | 522 s | measured runs |
| Evaluation, review r1 qualification | 21.46 s | 33.52 s | as restated in review r2 |
| Evaluation, review r2 qualification | 86.64 s | 134.94 s | review r2 |
| builder, revision 3: four guarded runs | 204.2 s | 323.7 s | measured: a targeted run (21.4 s, 32.2 CPU-s); a full v2 run (90.0 s, 144.0 CPU-s) before the R2-3 every-pair extension; that extension's targeted run (2.8 s, 3.6 CPU-s); the final run of section 2 (90.0 s, 144.0 CPU-s) |
| Evaluation, review r3 qualification | 91.65 s | 143.06 s | review r3, the final review of revision 3 |
| builder, revision 4: three guarded runs | 123.1 s | 194.1 s | measured: a targeted run (24.7 s, 37.6 CPU-s); the negative control of section 2 (1.5 s, 1.7 CPU-s); the final run of section 2 (96.8 s, 154.8 CPU-s) |
| Evaluation, review r4 qualification | 99.71 s | 158.13 s | review r4: the supplied tests (96.2 s supervised) and its 21 independent checks (3.5 s) |
| builder, revision 5: three guarded runs | 126.3 s | 199.1 s | measured: a targeted run (26.9 s, 41.0 CPU-s); the negative control of section 2 (1.8 s, 2.0 CPU-s); the final run of section 2 (97.6 s, 156.2 CPU-s) |
| **cumulative** | **1773.0 s (29 min 33 s)** | **2608.6 s (43.5 CPU-min)** | summed from the unrounded figures; revision 1's share is an estimate, so this is too |

- **Left:** 327.0 s wall and 991.4 CPU-s (16.5 CPU-min), for Evaluation's re-check of
  revision 5, above the 240 s wall reserve kept for it. One full run of the two v2 files
  takes about 98 s and 2.6 CPU-min, so the wall left covers three full runs.
- **The limit raise.** After review r4, 153.2 s of the 30 min wall limit were left
  (153.3 s by review r4's figures). That is less than the 240 s reserve for Evaluation's
  re-check alone, so revision 5 could not be qualified within it. The board raised the
  wall limit by 300 s. CPU was not the constraint, and its limit is unchanged.
- **Review r4's cumulative figures,** 1646.713 s and 2409.427 CPU-s, are 0.042 s and
  0.048 CPU-s below this ledger's 1646.755 s and 2409.475 CPU-s. Review r4 added its
  unrounded use to revision 4's rounded totals, 1547.0 s and 2251.3 CPU-s; this ledger
  sums unrounded figures.
- **Enforcement in revisions 3 to 5.** Every run went through a builder-side guard
  script, kept outside the repository. Before starting, it refused a run that the ledger
  could not afford, keeping the reserve. Each run got:
  - a fresh `--basetemp` and `TMPDIR` inside the scratch area;
  - `-o tmp_path_retention_policy=failed`, so pytest deletes each passing test's
    directory;
  - a poll of the scratch area every 0.25 s, with the process group killed at 900 MiB
    or at the wall allowance;
  - deletion of its directory afterwards, and its measured wall, CPU (the guard's own
    included), memory and scratch appended to the ledger.

  No run was killed. In revision 3 the peak scratch was 23 MB, and 16 MB in the final
  run. In revision 4 the runs added 16–24 MB, and in revision 5, 16–22 MB. The scratch
  area also held 0.58 GB of staging copies from the engineering-test work, which the
  guard's poll counted, so at the highest peak (0.60 GB) the 900 MiB kill threshold left
  about 0.34 GB.
- **A guard defect in revision 4.** The guard's running total left out Evaluation's r3
  entry, which its ledger holds apart from the builder's runs. Its allowances were
  therefore set against a total 91.6 s short: 1332.3 s used at the start of revision 4,
  not 1424.0 s.
  - Only the final run was affected: its wall kill was at 150 s, where the full ledger
    allowed 109.8 s. It took 96.8 s, so the reserve held.
  - The guard now counts every entry. The totals above include Evaluation's r3 entry.
  - In revision 5 the guard's totals included both of Evaluation's later entries, r3
    and r4. Each run's wall allowance was the smaller of its request and the 2100 s
    limit, less the reserve and everything used. The final run's allowance was 150 s,
    where 184.6 s were affordable; it took 97.6 s.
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
