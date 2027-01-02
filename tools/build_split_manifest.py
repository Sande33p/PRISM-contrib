"""Build the locked split manifest and its public summary from PR #21 release data.

Run it where the release data lives (Aurora), once per pinned release::

    PRISM_ALM_ROOT=<alm-release> PRISM_ALM_ORB_CACHE=<orb-cache> \\
    PRISM_SCITS_ROOT=<scits-release> PRISM_KEGG_ROOT=<kegg-release> \\
    PRISM_DREAM_ROOT=<dream-release> PRISM_TULU3_ROOT=<tulu3-release> \\
    PRISM_DATA_ROOT=<data-root> \\
    python tools/build_split_manifest.py --release pr21@<commit> \\
        --out <run-dir>/split_manifest.json --summary <run-dir>/split_summary.json

The data roots are the environment variables in PR #21's ``src/conf/data/omnimodal_mixture.yaml``
(``ALM`` tasks read ``understanding/`` and ``generation/`` under
``PRISM_ALM_ROOT``; SciTS reads ``text/`` and ``numerical/`` under
``PRISM_SCITS_ROOT``). ``PRISM_DATA_ROOT`` is the root the streamed loaders
read (KEGG's staged splits live under it). Each root can also be given as a
flag, which wins over the environment. A task whose root is not configured,
or that has no resolver, is recorded as BLOCKED with that reason, never
skipped.

The manifest is written once: a rerun that would change its content is refused
(delete the old manifest deliberately to rebuild). The public summary holds
only opaque IDs, digests, sizes and reason codes, and is rewritten whenever the
manifest on disk is confirmed.

Exit codes: 0 manifest written or unchanged (BLOCKED tasks are reported, not
errors), 1 refused or invalid, 2 usage error, 3 overlaps found with
``--fail-on-overlap``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.data import split_manifest as sm
from src.data import split_resolvers as sr

# Environment variable -> command-line flag.
ROOT_FLAGS: Mapping[str, str] = {
    "PRISM_ALM_ROOT": "--alm-root",
    "PRISM_ALM_ORB_CACHE": "--alm-orb-cache",
    "PRISM_SCITS_ROOT": "--scits-root",
    "PRISM_KEGG_ROOT": "--kegg-root",
    "PRISM_DREAM_ROOT": "--dream-root",
    "PRISM_TULU3_ROOT": "--tulu3-root",
    sr.DATA_ROOT_ENV: "--data-root",
}


def _dest(env: str) -> str:
    return ROOT_FLAGS[env].lstrip("-").replace("-", "_")


def parse_carve_out(text: str) -> tuple[str, sm.ValidationPolicy]:
    """Parse ``TASK=SEED:FRACTION`` into a task and its carve-out policy."""
    try:
        task, spec = text.split("=", 1)
        seed_text, fraction_text = spec.split(":", 1)
        seed, fraction = int(seed_text), float(fraction_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--carve-out takes TASK=SEED:FRACTION, got {text!r}"
        ) from exc
    if task not in sm.SCORED_TASKS:
        raise argparse.ArgumentTypeError(f"--carve-out task must be one of {sm.SCORED_TASKS}")
    try:
        return task, sm.ValidationPolicy.carve_out(seed, fraction)
    except sm.SplitManifestError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_tasks(text: str) -> tuple[str, ...]:
    """Parse a comma-separated task list (source keys from ``SOURCES``)."""
    tasks = tuple(t.strip() for t in text.split(",") if t.strip())
    unknown = [t for t in tasks if t not in sm.SOURCES]
    if not tasks or unknown or len(set(tasks)) != len(tasks):
        raise argparse.ArgumentTypeError(f"--tasks takes distinct names from {sm.SOURCES}")
    return tasks


def configured_roots(
    flags: Mapping[str, str | None], environ: Mapping[str, str]
) -> dict[str, str | None]:
    """Return each root variable's value: the flag if given, else the environment."""
    roots: dict[str, str | None] = {}
    for env in ROOT_FLAGS:
        value = flags.get(env) or environ.get(env) or None
        roots[env] = value
    return roots


def _join(base: str | None, sub: str | None) -> Path | None:
    if not base:
        return None
    return Path(base) / sub if sub else Path(base)


def resolve_task(
    task: str,
    release: str,
    roots: Mapping[str, str | None],
    resolvers: Mapping[str, sr.Resolver],
) -> sr.TaskResolution:
    """Run one task's resolver, or return its explicit BLOCKED resolution."""
    env, sub = sr.ROOT_ENV[task]
    expected = sr.EXPECTED_SPLITS.get(task)
    root = _join(roots.get(env), sub)
    if root is None:
        return sr.blocked_resolution(
            task,
            "data_root_not_configured",
            f"set {env} or pass {ROOT_FLAGS[env]}",
            expected,
        )
    cache_env = sr.CACHE_ENV.get(task)
    cache = None if cache_env is None else _join(roots.get(cache_env[0]), cache_env[1])
    resolver = resolvers.get(task)
    if resolver is None:
        return sr.blocked_resolution(
            task, "no_resolver", f"no split resolver is registered for {task}", expected
        )
    data_root = _join(roots.get(sr.DATA_ROOT_ENV), None)
    resolution = resolver(sr.ResolveContext(task, release, root, cache, data_root))
    if not isinstance(resolution, sr.TaskResolution) or resolution.entry.task != task:
        raise sm.SplitManifestError(f"the {task} resolver returned a foreign resolution")
    return resolution


def apply_carve_out(
    resolution: sr.TaskResolution, policy: sm.ValidationPolicy
) -> tuple[sr.TaskResolution, str | None]:
    """Apply a training-only carve-out; return the result and a note if it was not applied."""
    entry = resolution.entry
    train = entry.partition("train")
    if entry.validation.kind != "fixed_final_checkpoint":
        raise sm.SplitManifestError(
            f"{entry.task} already has a {entry.validation.kind} validation policy; "
            "a carve-out would replace it"
        )
    if train is None or not train.ready:
        return resolution, f"{entry.task}: train is BLOCKED, so no carve-out was applied"
    records = sm.carve_out_validation(resolution.records, policy)
    partitions = entry.partitions + (sm.Partition("validation", train.split),)
    return (
        replace(
            resolution,
            entry=sm.TaskEntry(entry.task, partitions, policy),
            records=records,
        ),
        None,
    )


def _merge_sources(resolutions: Sequence[sr.TaskResolution]) -> tuple[sm.SourceRevision, ...]:
    merged: dict[str, sm.SourceRevision] = {}
    for resolution in resolutions:
        for source in resolution.sources:
            known = merged.setdefault(source.name, source)
            if known != source:
                raise sm.SplitManifestError(
                    f"source {source.name!r} is declared with two different revisions"
                )
    return tuple(merged.values())


def load_corrections(path: Path) -> tuple[sm.Correction, ...]:
    """Read ``{"corrections": [{"example_id": ..., "code": ...}, ...]}``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"corrections"}:
        raise sm.SplitManifestError('a corrections file holds exactly {"corrections": [...]}')
    items = data["corrections"]
    if not isinstance(items, list):
        raise sm.SplitManifestError("corrections must be a list")
    return tuple(sm.Correction.from_dict(item) for item in items)


def build_manifest(
    release: str,
    tasks: Sequence[str],
    roots: Mapping[str, str | None],
    *,
    resolvers: Mapping[str, sr.Resolver] | None = None,
    carve_outs: Mapping[str, sm.ValidationPolicy] | None = None,
    corrections: Sequence[sm.Correction] = (),
) -> tuple[sm.SplitManifest, tuple[str, ...]]:
    """Resolve ``tasks`` and assemble the manifest; return it and builder notes."""
    registry = sr.RESOLVERS if resolvers is None else resolvers
    policies = dict(carve_outs or {})
    unknown = sorted(set(policies) - set(tasks))
    if unknown:
        raise sm.SplitManifestError(f"--carve-out names tasks that are not built: {unknown}")
    notes: list[str] = []
    resolutions = []
    for task in tasks:
        resolution = resolve_task(task, release, roots, registry)
        if task in policies:
            resolution, note = apply_carve_out(resolution, policies[task])
            if note:
                notes.append(note)
        notes.extend(resolution.notes)
        resolutions.append(resolution)
    manifest = sm.SplitManifest(
        release=release,
        sources=_merge_sources(resolutions),
        tasks=tuple(r.entry for r in resolutions),
        records=tuple(rec for r in resolutions for rec in r.records),
        exclusions=tuple(e for r in resolutions for e in r.exclusions),
        corrections=tuple(c for r in resolutions for c in r.corrections) + tuple(corrections),
        statistics=tuple(s for r in resolutions for s in r.statistics),
    )
    fits = [fit for r in resolutions for fit in r.fits]
    if fits:
        # Refits are checked against the assembled split records (their digest
        # binds to ``split_digest``, which the checks themselves do not change).
        checks = tuple(sr.check_fit(manifest, fit) for fit in fits)
        manifest = replace(manifest, statistics=manifest.statistics + checks)
    return manifest, tuple(notes)


def write_summary(path: Path, manifest: sm.SplitManifest) -> None:
    """Atomically write the public summary of ``manifest``."""
    text = json.dumps(sm.public_view(manifest), indent=2, sort_keys=True, ensure_ascii=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def summary_lines(manifest: sm.SplitManifest, notes: Sequence[str]) -> list[str]:
    """Return the human-readable build summary (no paths, no raw text)."""
    lines = [f"split manifest {manifest.digest} release {manifest.release}"]
    for row in sm.split_sizes(manifest):
        lines.append(
            f"  {row.task:<15} {row.role:<12} {row.split:<20} {row.bucket:<12} "
            f"examples={row.examples} source_free={row.source_free}"
        )
    for entry in manifest.tasks:
        for role, blocker in entry.blockers:
            lines.append(f"  BLOCKED {entry.task} {role}: {blocker.code}")
    for check in manifest.statistics:
        lines.append(f"  statistic {check.task}/{check.name}: {check.status} ({check.code})")
    corrected = sm.check_disjointness(manifest)
    reference = sm.check_disjointness(manifest, corrected=False)
    lines.append(f"  overlaps: {len(corrected)} corrected view, {len(reference)} reference view")
    lines.extend(f"  note: {note}" for note in notes)
    return lines


def make_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--release", required=True, help="pinned PR #21 release label")
    parser.add_argument("--out", required=True, type=Path, help="manifest JSON to write")
    parser.add_argument("--summary", required=True, type=Path, help="public summary JSON")
    parser.add_argument(
        "--tasks",
        type=parse_tasks,
        default=sm.SOURCES,
        help=f"comma-separated subset of {','.join(sm.SOURCES)} (default: all)",
    )
    parser.add_argument(
        "--carve-out",
        type=parse_carve_out,
        action="append",
        default=[],
        metavar="TASK=SEED:FRACTION",
        help=f"seeded training-only validation carve-out ({sm.CARVE_OUT_METHOD})",
    )
    parser.add_argument(
        "--corrections", type=Path, help="JSON file of explicit corrections to apply"
    )
    parser.add_argument(
        "--fail-on-overlap",
        action="store_true",
        help="exit 3 when the corrected view still has overlaps",
    )
    for env, flag in ROOT_FLAGS.items():
        parser.add_argument(flag, dest=_dest(env), help=f"overrides ${env}")
    return parser


def main(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
    resolvers: Mapping[str, sr.Resolver] | None = None,
) -> int:
    """Run the builder; return the process exit code."""
    args = make_parser().parse_args(argv)
    env = os.environ if environ is None else environ
    roots = configured_roots({e: getattr(args, _dest(e)) for e in ROOT_FLAGS}, env)
    carve_outs: dict[str, sm.ValidationPolicy] = {}
    for task, policy in args.carve_out:
        if task in carve_outs:
            print(f"error: --carve-out names {task} twice", file=sys.stderr)
            return 2
        carve_outs[task] = policy
    try:
        corrections = () if args.corrections is None else load_corrections(args.corrections)
        manifest, notes = build_manifest(
            args.release,
            args.tasks,
            roots,
            resolvers=resolvers,
            carve_outs=carve_outs,
            corrections=corrections,
        )
        written = sm.write_manifest(args.out, manifest)
        write_summary(args.summary, manifest)
    except (sm.SplitManifestError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{'wrote' if written else 'unchanged'} {args.out.name}")
    print("\n".join(summary_lines(manifest, notes)))
    if args.fail_on_overlap and sm.check_disjointness(manifest):
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
