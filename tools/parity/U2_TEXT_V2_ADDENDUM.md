# U2 BF16 first-step screen, protocol v2.1: operational addendum (draft A1, third reissue)

**Status.** Draft for Evaluation's freeze check of package revision 5.
- **First issue** (package revision 2, SHA256
  `516029ab340349cd1f33ce61c871ba68fcdf01c20df60cdc06ceaae46d4bd1da`): review r2 did not
  adopt it.
- **First reissue** (package revision 3, SHA256
  `d40770a4bcc9c794b2df5c38677a918976111c872d230b2dd76152c2a79ad9e0`): it corrected the
  completion and signal claims (finding R2-1). Evaluation adopted it unchanged with its
  freeze of revision 3, as Paperclip document revision
  `2c96d95e-2c54-4bb3-978d-af1441caa622`.
- **Second reissue** (package revision 4, SHA256
  `12654b30cc1ec96a7f020b6c060b1530c95eeaee22674bbfb69df04eb010c887`): it carried
  revision 4's hashes and added the evidence sync (section 2). Review r4 requested
  changes to revision 4's driver and scorer, so it was not adopted.
- **This third reissue** carries revision 5's driver and scorer hashes. Nothing else
  changes: revision 5 changes how staging refusals and two evidence records are scored,
  not the schedule, the receipt, the resources, the launch template or what each exit
  code means.

It binds nothing until it is posted unchanged as a versioned Paperclip document, and the
admission record names that document's revision and the SHA256 of its body
(`operational_addendum_revision`, `operational_addendum_sha256`). It authorizes no job.

**Applies to.**
- Protocol v2.1: document revision `0c0c0960-ae5f-42ea-af3b-342e910ce9ea`, body SHA256
  `d965ad6bc41dc36028e4a947400993c60834797af843addad3e382e2cdacebd4`.
- The package it was written against. A change to any of these files re-issues this
  addendum.

| File | SHA256 |
|---|---|
| `tools/parity/u2_text_v2.py` (driver) | `df24c23dd74b76042496392705d8a8fae12538889f09a5a3585dcf631616024d` |
| `tools/parity/u2_text_v2_score.py` (scorer) | `7391787d6f98dc45a68881fe35bf7cfd5aa2f4fba804aedc28b0db922eea6ef1` |
| `tools/parity/u2_text.py` (v1 evaluator, frozen) | `74366e7678bbefa3d6b7ffd54b76478759e76f6bed07140cee9a8cd961ec691e` |
| `tests/fixtures/u2_aurora_text_parity_v1.json` (frozen) | `103aeddaf7175f74513f29ca748d3b331726468b5d35fdeff033079c9843c48f` |

**Replaces** only v2.1's v1-era allocation: at most 1097 s (0.304722 node-hours), setup
≤ 900 s, stop admitting forwards at 1020 s, and finalize by 1080 s. Everything else in
v2.1 stands: cases, paths, quantities, thresholds, gates, verdict rules and B.

## 1. Schedule

Times are seconds from the origin captured on the job script's first executable line and
passed as `--deadline-origin-epoch-s`. The driver refuses an origin that is not finite, or
that is not within [0, 3600) s before its own start.

| Deadline | s | Enforced by | Effect if missed |
|---|---|---|---|
| `setup_complete_by` | 2100 | driver, when the pre-session full verification ends | no forward is admitted; recorded |
| `stop_admitting_forwards_at` | 2700 | driver, before each forward | the forward is refused unexecuted and recorded; the session stops |
| `final_verification_start_by` | 3060 | driver | the post-session full verification is skipped and recorded |
| `finalize_by` | 3300 | driver: the receipt records when the evidence was durable, and the check after the receipt confirms or withdraws it (section 2) | no pass; the evidence is still written |
| watchdog SIGTERM | 3420 | job script, `timeout` | the driver records the signal and finalizes partial evidence |
| watchdog SIGKILL | 3480 | job script, `timeout -k 60` | hard kill; no confirmed receipt |
| PBS walltime | 3600 | PBS | |

- **No pass, and no FAIL on its own.** A missed deadline, a signal, or an absent,
  unconfirmed or withdrawn receipt never gives a pass, and never gives FAIL by itself. A
  FAIL whose evidence verified stands.
- **The scorer re-checks the recorded stage times.** Each required stage must be
  recorded, the times must not decrease, and each stage must fall within its deadline.
  Every path must be admitted before 2700 s. A recorded schedule other than this one is
  UNRESOLVED.
- **The prologue comes out of the margin.** The origin falls after PBS's start by the
  prologue time. The 120 s between SIGKILL and walltime absorbs it (section 6, item 4).

## 2. Completion receipt

**Order of writes.** `finalize` creates each of its files once, with exclusive create,
and fsyncs it. It fsyncs the output directory after each step that creates, replaces or
removes a file.
1. `finalization-in-progress`, a marker, as finalization starts.
2. The evidence files the session wrote are each read, fsynced and hashed for the
   manifest (new in revision 4). v1's writers sync only the events journals. The
   directory sync after the marker covers these files' entries. A failed sync stops
   finalization before `result.json` is written, so the marker stays.
3. `result.json`, then `artifact-manifest.json`.
4. `finalization-receipt.json`.
5. The confirming check (below). To withdraw the receipt, it writes a withdrawn copy to
   `finalization-receipt.json.withdrawal` and renames it over the receipt atomically.
6. The marker is removed.

| Receipt field (schema 2) | Meaning |
|---|---|
| `schema_version` | 2 |
| `result_sha256`, `manifest_sha256` | SHA256 of the two files as written |
| `finalize_start_s` | the `finalize_start` stage mark, which must be `result.json`'s last stage mark |
| `scored_s` | the clock read after scoring |
| `evidence_written_s` | the clock read after `result.json` and the manifest were fsynced and the directory synced |
| `finalize_by_s` | 3300 |
| `termination` | the first SIGTERM or SIGINT recorded when the receipt was built, counting from the handler's installation at driver start; otherwise null. A withdrawn copy carries the signal the check found |
| `complete_within_deadline` | true only if `evidence_written_s` ≤ `finalize_by_s` and `termination` is null; false in a withdrawn copy |
| `withdrawn` | null; in a withdrawn copy, the check's reasons |

Times are elapsed seconds from the origin. `result.json`'s `finalization` record holds
`start_s`, `scored_s` and `finalize_by_s`, which must equal the receipt's.

**The completion cutoff is the confirming check.** It runs once the receipt is durable.
It reads the clock, then the signal state. If the receipt shows completion and the clock
read is past 3300 s, or a signal has been recorded, the receipt is withdrawn. The marker
is removed only after the check.

**A pass candidate (exit 3) needs all of these** in the independent re-score. Otherwise
the result is UNRESOLVED, or FAIL if a verified failure stands.
- The marker is absent.
- The receipt exists and parses, and it is schema 2 with exactly the fields above.
- Its two hashes match the retained `result.json` and manifest. A mismatch is an
  integrity problem.
- `termination` and `withdrawn` are null, and `complete_within_deadline` is true.
- Its times are finite and not negative, with `finalize_start_s` ≤ `scored_s` ≤
  `evidence_written_s` ≤ 3300, and `finalize_by_s` is 3300.
- `finalize_start_s` and `scored_s` equal `result.json`'s `finalization` record, and
  `finalize_start_s` is its last stage mark.

An impossible or contradictory record is UNRESOLVED, never FAIL.

**What a confirmed receipt guarantees,** given the reviewed driver:
- the evidence files the manifest lists, `result.json` and the manifest were durable by
  3300 s;
- the receipt was then durable, and the check after it read the clock at or before
  3300 s;
- no SIGTERM or SIGINT was recorded from the handler's installation through that check.

A standing receipt does not retain the check's own clock reading; a withdrawn copy
records it in `withdrawn`.

**What it does not cover.**
- **The steps after the check:** removing the marker, syncing the directory and exiting.
  A kill or error before the marker's removal is durable leaves the marker, so the
  result is UNRESOLVED. A signal after the check is not recorded and changes nothing
  retained.
- **The pre-finalization window** (below).
- **What the driver cannot observe:** SIGKILL, a node failure or PBS ending the job. These
  leave the marker or no receipt, so the result is UNRESOLVED.

**Signal handling.**
- **During the session:** the first SIGTERM or SIGINT raises once and the session
  unwinds. Finalization records it in `result.json` and the receipt, so there is no pass.
- **During finalization:** signals are deferred from the first statement of `finalize`
  and recorded, not raised. The record is still complete, scored and hashed.
  - A signal recorded before the receipt is built is in its `termination`.
  - A signal recorded after that, up to the check, withdraws the receipt.
- **Just before finalization:** a first signal in the few instructions between the end of
  the session and that first statement aborts finalization instead. That leaves no
  result and no receipt, so the outcome is UNRESOLVED. This errs toward no outcome, never
  toward a pass; a FAIL observed in that session would be lost. Review r2 accepted this
  as a disclosed limitation.
- **Later signals:** a second signal is ignored. A signal after the check changes nothing
  retained. Exit codes then come from `timeout` or the shell (section 5); the independent
  re-score decides the outcome.

**Tested** with an injected clock and local signal handlers, not with PBS or PALS:
- a clock read past 3300 s at the check withdraws the receipt;
- a signal recorded after the receipt write withdraws it;
- a kill between the receipt write and the check leaves the marker, which is UNRESOLVED;
- every evidence file is fsynced as it is hashed, and a failed sync leaves the marker
  and no `result.json` or receipt (new in revision 4, with an injected fsync failure);
- finalization whose evidence is written after 3300 s gives no pass;
- impossible, negative, non-finite or contradictory receipt times are UNRESOLVED.

## 3. Resource accounting

| Resource | Allocation | Basis |
|---|---|---|
| Nodes | 1, debug queue, `select=1` | one process on one device, `xpu:0` |
| Walltime | 01:00:00 (3600 s) | the schedule in section 1 |
| Node-hours | 1.0; needs explicit board approval | exceeds v2.1's 1097 s (0.304722 node-hours) |
| Expected use | ≈ 925–970 s (0.26–0.27 node-hours) | Phase B timings (package document, section 4); an estimate, not a bound |
| Jobs | one; no retry and no chaining | |
| Retained evidence | at most 256 MiB; ≈ 20.4 MB expected | package document, section 4; the driver does not enforce the cap |
| Other storage | none beyond the output directory; no checkpoint copy | |

## 4. Launch template

This follows Phase B's `plan/job.sh`, generated by `tools/launch_aurora_u2_parity.py`.
Changes are marked `v2:`, and `<...>` values are fixed in the launch packet.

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

**Independent re-score.** This runs offline, after the job. The admission record is the
run-context file the launch packet names, read from outside the evidence directory. The
job script's own files are named as external logs.

```bash
python -I tools/parity/u2_text_v2_score.py --evidence-dir <output directory> \
    --output <report outside the output directory> --admission-record <run context> \
    --external-file stdout.log --external-file stderr.log --external-file exit-status.json
```

## 5. Exit statuses

| Code | Meaning |
|---|---|
| 1 | FAIL-screen |
| 3 | pass candidate pending review; needs the confirmed receipt (section 2) |
| 2 | anything else, including a refusal, an internal error, an error after finalization or synthetic evidence |
| 124 | the watchdog's TERM ended the run. A TERM the driver recorded by the confirming check is in `result.json`, the receipt or its withdrawn copy, and none of these is a pass |
| 137 | SIGKILL; `hard_kill` is true |
| 143 | the job script itself received TERM, for example from `qdel` |

- **Codes 1, 2 and 3** pass through `mpiexec` and `timeout` unchanged. Phase B's
  `exit-status.json` recorded the v1 driver's exit 1 (result `fail`) through the same
  `mpiexec`.
- **Codes 124 and 137** are GNU `timeout`'s documented codes: 124 on timeout without
  `--preserve-status`, and 137 when KILL is sent.
- **Local check:** a scaled local copy of the control flow gave exactly 2, then 124, then
  137 with `hard_kill` true, and wrote valid JSON each time.
  - **Setup:** the copy sent TERM at 2 s and KILL 1 s later, used a stand-in Python
    child, and ran on macOS's BSD `timeout`.
  - **Scope:** it checks the shell logic only, not PALS or PBS.

## 6. Open items for the launch packet

The launch packet must still be separately reviewed.

1. **TERM forwarding is unverified.** TERM may not reach the Python rank through PALS
   `mpiexec`.
   - **Why the risk is bounded:** the driver's own deadlines do not depend on the signal,
     and nothing passes without a confirmed receipt. If TERM is not forwarded, the KILL
     at 3480 s or PBS at 3600 s ends the run, and the result is UNRESOLVED.
   - **Decision for Infrastructure:** confirm forwarding, or run the single process
     without `mpiexec`.
2. **The walltime needs explicit approval.** The board must approve 1.0 node-hour at
   launch (section 3).
3. **The packet fixes the remaining details.**
   - It fixes the allocation, command, storage paths, hashes and the watchdog.
   - The run context carries every `REQUIRED_CONTEXT` key. Its `v2_observer_sha256` and
     `v2_scorer_sha256` must equal the table above, and its operational addendum fields
     must name this document as posted.
   - The checkout is clean at the reviewed commit.
   - The packet retains the run context outside the evidence directory for the
     independent re-score.
4. **The PBS prologue is unmeasured.** The time from PBS's start to the script's first
   line comes out of the 120 s margin. Infrastructure should confirm it is well under
   that.
