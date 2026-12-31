"""U2 (u2_native) launch helpers, kept apart from the shared launcher module."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

try:
    from ._launch_common import clean_hydra_value, load_model_group_config, resolve_hydra_override
except ImportError:  # run as a script from tools/
    from _launch_common import clean_hydra_value, load_model_group_config, resolve_hydra_override

# ---------------------------------------------------------------------------
# U2 (u2_native) launch helpers
# ---------------------------------------------------------------------------
#
# A run whose model selects the u2_native backend needs the pinned asset variables
# (PRISM_U2_*) and the omnimodal data roots (PRISM_*_ROOT) on every node. PBS does not
# propagate the submitting environment, so the launchers write them into the job script.
# Nothing here changes a launch whose model is not u2_native.

U2_BACKEND = "u2_native"
U2_ENV_PREFIX = "PRISM_U2_"

# Data-root variable -> the Hydra key that carries it (src/conf/config.yaml, data group).
U2_DATA_ROOTS: dict[str, str] = {
    "PRISM_ALM_ROOT": "data.alm_root",
    "PRISM_ALM_ORB_CACHE": "data.alm_orb_cache",
    "PRISM_SCITS_ROOT": "data.scits_root",
    "PRISM_KEGG_ROOT": "data.kegg_root",
    "PRISM_DREAM_ROOT": "data.dream_root",
    "PRISM_TULU3_ROOT": "data.tulu3_root",
}
# Forwarded to the job but not turned into overrides.
U2_PLAIN_ENV = (
    "PRISM_DATA_ROOT",
    "PRISM_CSP_DIR",
    "PRISM_INTERN_S2_TS_WEIGHTS",
    "PRISM_KEGG_DNA_TOKENIZER",
)
# The asset pin that may stay unset.
U2_OPTIONAL_ASSETS = ("PRISM_U2_TOKENIZER_DIGEST",)
# Opt-in job settings of a U2 run. Like every PRISM_U2_* variable they are forwarded to the
# job; each rank then applies them after the launcher's shared Hugging Face cache exports,
# which would otherwise win (transformers 4.x reads TRANSFORMERS_CACHE first).
U2_HUB_CACHE_ENV = "PRISM_U2_HF_HUB_CACHE"  # becomes HF_HUB_CACHE and TRANSFORMERS_CACHE
U2_PYTHONPATH_ENV = "PRISM_U2_PYTHONPATH"  # goes in front of PYTHONPATH (an overlay)
U2_OPT_IN_ENV = (U2_HUB_CACHE_ENV, U2_PYTHONPATH_ENV)

_SAFE_ENV_VALUE = re.compile(r"[^\s\"'`$\\;&|<>(){}*?!#]+")


def u2_backend_selected(
    model_group_config: dict[str, Any],
    overrides: dict[str, Any],
    unknown_args: list[str],
    prism_dir: str | os.PathLike | None = None,
) -> bool:
    """Return True when the run's model resolves to the u2_native backend.

    Looks at a ``model.backend`` override first, then at the model group's own ``backend``
    field, then at the group's ``defaults`` list (a group may inherit u2_native).
    """
    backend = resolve_hydra_override(overrides, unknown_args, "model.backend", None)
    if backend is not None:
        return backend == U2_BACKEND
    if clean_hydra_value(model_group_config.get("backend")) == U2_BACKEND:
        return True
    for entry in model_group_config.get("defaults") or []:
        if entry == U2_BACKEND:
            return True
        if prism_dir is not None and isinstance(entry, str) and entry != "_self_":
            inherited = load_model_group_config(prism_dir, entry)
            if clean_hydra_value(inherited.get("backend")) == U2_BACKEND:
                return True
    return False


def u2_required_asset_vars(prism_dir: str | os.PathLike) -> tuple[str, ...]:
    """Return the PRISM_U2_* variables the strict loader needs, read from the repo.

    ``src/backends/u2_options.py`` is standard-library only, so it is loaded by path (the
    launcher never imports torch). Falls back to an empty tuple when the file is absent.
    """
    path = Path(prism_dir) / "src" / "backends" / "u2_options.py"
    if not path.is_file():
        return ()
    import importlib.util

    spec = importlib.util.spec_from_file_location("_prism_u2_options", path)
    if spec is None or spec.loader is None:
        return ()
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolves annotations through sys.modules
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return tuple(
        module.ASSET_ENV[name] for name in module.ASSET_OPTIONS if name in module.ASSET_ENV
    )


def u2_forwarded_env(environ: dict[str, str], env_config: dict[str, str]) -> list[tuple[str, str]]:
    """Return the (variable, value) pairs to export into a U2 job, sorted by variable.

    The shell environment wins over ``.env``. A value that a shell would reinterpret is
    refused rather than quoted, so the job script never carries an expansion.
    """
    wanted = set(U2_DATA_ROOTS) | set(U2_PLAIN_ENV)
    pairs: dict[str, str] = {}
    for layer in (env_config, environ):
        for key, value in layer.items():
            if (key.startswith(U2_ENV_PREFIX) or key in wanted) and value:
                pairs[key] = value
    for key, value in pairs.items():
        if not _SAFE_ENV_VALUE.fullmatch(value):
            raise ValueError(f"{key} holds a character a job script cannot carry safely")
    return sorted(pairs.items())


def u2_env_block(pairs: list[tuple[str, str]]) -> str:
    """Return the bash lines that export ``pairs`` and force the offline flags."""
    lines = [
        "",
        "# --- U2 asset and data variables (PBS does not propagate the submitting shell) ---",
    ]
    lines.extend(f'export {key}="{value}"' for key, value in pairs)
    lines.extend(
        [
            "# U2 loads pinned local files only: no hub or dataset traffic from the job.",
            "export HF_HUB_OFFLINE=1",
            "export TRANSFORMERS_OFFLINE=1",
            "export HF_DATASETS_OFFLINE=1",
        ]
    )
    return "\n".join(lines) + "\n"


def u2_rank_env_block(pairs: list[tuple[str, str]]) -> str:
    """Return the per-rank exports of the opt-in U2 settings in ``pairs`` ("" when none is set).

    The launcher puts this right after the rank's shared Hugging Face cache exports, so a set
    ``PRISM_U2_HF_HUB_CACHE`` wins for HF_HUB_CACHE and TRANSFORMERS_CACHE, and a set
    ``PRISM_U2_PYTHONPATH`` goes in front of PYTHONPATH. The lines refer to the variables the
    job already exports (values checked by :func:`u2_forwarded_env`) and hold no apostrophe,
    because the rank block is one single-quoted string.
    """
    present = {key for key, _ in pairs}
    lines = []
    if U2_HUB_CACHE_ENV in present:
        lines.append(f'export HF_HUB_CACHE="${U2_HUB_CACHE_ENV}"')
        lines.append(f'export TRANSFORMERS_CACHE="${U2_HUB_CACHE_ENV}"')
    if U2_PYTHONPATH_ENV in present:
        lines.append(f'export PYTHONPATH="${U2_PYTHONPATH_ENV}${{PYTHONPATH:+:$PYTHONPATH}}"')
    if not lines:
        return ""
    used = ", ".join(key for key in U2_OPT_IN_ENV if key in present)
    return "\n" + "\n".join([f"# --- U2 opt-in settings ({used}) ---", *lines])


def u2_data_overrides(pairs: list[tuple[str, str]], existing_keys: set[str]) -> list[str]:
    """Return ``data.*_root=<path>`` overrides for the data roots that are set."""
    values = dict(pairs)
    return [
        f"{key}={values[var]}"
        for var, key in U2_DATA_ROOTS.items()
        if var in values and key not in existing_keys
    ]


def u2_missing_assets(required: tuple[str, ...], pairs: list[tuple[str, str]]) -> list[str]:
    """Return the required asset variables that are not set."""
    present = {key for key, _ in pairs}
    return [var for var in required if var not in present and var not in U2_OPTIONAL_ASSETS]


def mpiexec_lines(script_text: str) -> list[str]:
    """Return the mpiexec invocation line(s) of a generated job script."""
    return [line for line in script_text.splitlines() if line.lstrip().startswith("mpiexec ")]


def train_command_lines(script_text: str) -> list[str]:
    """Return the ``python src/train.py ...`` line(s) every rank runs."""
    return [line for line in script_text.splitlines() if line.startswith("python src/train.py")]
