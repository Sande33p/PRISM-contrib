"""Shared scaffolding for the Aurora launchers.

The three launchers (`launch_aurora.py`, `launch_aurora_daos.py`,
`launch_aurora_web.py`) duplicate ~80% of their setup code. Memory note
`launcher_consolidation_aspiration` describes the target: one entry with
`--storage {daos,lustre,webdataset-staged}`.

This module is the first step. It exposes helpers the existing launchers
can incrementally adopt — without changing the qsub path or env-var
handling that has a long history of silent failures (see
launcher_smoke_harness_bug, launcher_aurora_web_bugs memory notes).

The full unified launcher lands in a follow-up PR after each helper here
has been adopted by all three launchers and validated via Aurora smokes.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

DEFAULT_IMAGE_ENCODER_ID = "google/siglip2-base-patch16-224"


def load_dotenv(path: str | os.PathLike | None = None) -> dict[str, str]:
    """Parse a `.env` file (KEY=VALUE per line, # comments) and mirror values
    into `os.environ` for keys not already present.

    Currently used by `launch_aurora.py` and `launch_aurora_web.py`. The DAOS
    launcher does not call this — adding it there is a follow-up.

    Returns the parsed dict so callers can extract defaults via
    `env_config.get("PRISM_DIR", ...)`.
    """
    env_path = Path(path) if path is not None else Path(os.getcwd()) / ".env"
    env_config: dict[str, str] = {}
    if not env_path.exists():
        return env_config
    print(f"Loading configuration from {env_path}")
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip("'").strip('"')
            env_config[key] = val
            if key not in os.environ:
                os.environ[key] = val
    return env_config


def lookup_experiment(
    design_file: str | os.PathLike,
    design_id: str,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    """Find a design (or variant) in a PRISM design YAML and return
    (target_exp, parent_exp, final_overrides).

    `parent_exp` is the enclosing design when the match is a variant; None
    when the match is a top-level entry. `final_overrides` merges in this
    order (later wins):
        parent.common_overrides → parent.overrides
        → variant.common_overrides → variant.overrides

    This is a superset of the pre-extraction launcher behavior, which
    ignored `variant.common_overrides`. No variant in
    `experiments/prism_designs.yaml` currently defines `common_overrides`,
    so the merged output is identical today; the extra layer is
    future-proofing for variants that want their own shared block.

    Raises SystemExit(1) on missing file or unknown design_id so callers
    can stay direct (no exception bubbling required).
    """
    if not os.path.exists(design_file):
        print(f"Error: Design file '{design_file}' not found.")
        sys.exit(1)
    with open(design_file) as f:
        data = yaml.safe_load(f)

    target_exp: dict[str, Any] | None = None
    parent_exp: dict[str, Any] | None = None
    final_overrides: dict[str, Any] = {}

    for exp in data.get("experiments", []):
        if exp.get("id") == design_id:
            target_exp = exp
            parent_exp = exp
            final_overrides = exp.get("common_overrides", {}).copy()
            final_overrides.update(exp.get("overrides", {}))
            break
        if "variants" in exp:
            parent_overrides = exp.get("common_overrides", {}).copy()
            parent_overrides.update(exp.get("overrides", {}))
            for variant in exp["variants"]:
                if variant.get("id") == design_id:
                    target_exp = variant
                    parent_exp = exp
                    final_overrides = parent_overrides.copy()
                    final_overrides.update(variant.get("common_overrides", {}))
                    final_overrides.update(variant.get("overrides", {}))
                    break
        if target_exp is not None:
            break

    if target_exp is None:
        print(f"Error: Experiment ID '{design_id}' not found in '{design_file}'")
        sys.exit(1)

    return target_exp, parent_exp, final_overrides


def clean_hydra_value(value: Any) -> str | None:
    """Normalize a scalar Hydra override value for launcher-side decisions."""
    if value is None:
        return None
    value = str(value).strip()
    if (value.startswith("'") and value.endswith("'")) or (
        value.startswith('"') and value.endswith('"')
    ):
        value = value[1:-1]
    if value.lower() in {"", "none", "null"}:
        return None
    return value


def resolve_hydra_override(
    overrides: dict[str, Any],
    unknown_args: list[str],
    key: str,
    default: Any = None,
) -> str | None:
    """Resolve a key from experiment overrides plus CLI Hydra overrides.

    The launchers need this before Hydra runs so they can stage all requested
    HuggingFace caches. CLI overrides are last-write-wins, matching Hydra.
    """
    value = overrides.get(key, default)
    accepted_keys = {key, f"+{key}", f"++{key}"}
    for arg in unknown_args:
        if "=" not in arg or arg.startswith("--"):
            continue
        raw_key, raw_value = arg.split("=", 1)
        if raw_key.strip("'\"") in accepted_keys:
            value = raw_value
    return clean_hydra_value(value)


def load_model_group_config(
    prism_dir: str | os.PathLike,
    model_group: str | None,
) -> dict[str, Any]:
    """Load ``src/conf/model/<model_group>.yaml`` when a design overrides it."""
    model_group = clean_hydra_value(model_group)
    if not model_group:
        return {}
    model_path = Path(prism_dir) / "src" / "conf" / "model" / f"{model_group}.yaml"
    if not model_path.exists():
        return {}
    with open(model_path) as f:
        return yaml.safe_load(f) or {}


def hf_cache_dir(model_id: str | None) -> str | None:
    """Return the HuggingFace cache directory name for a model ID."""
    model_id = clean_hydra_value(model_id)
    if model_id is None or model_id.startswith("/"):
        return None
    return "models--" + model_id.replace("/", "--")


def unique_hf_cache_dirs(model_ids: list[str | None]) -> list[str]:
    dirs: list[str] = []
    seen: set[str] = set()
    for model_id in model_ids:
        model_dir = hf_cache_dir(model_id)
        if model_dir and model_dir not in seen:
            seen.add(model_dir)
            dirs.append(model_dir)
    return dirs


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
U2_PLAIN_ENV = ("PRISM_DATA_ROOT", "PRISM_CSP_DIR", "PRISM_INTERN_S2_TS_WEIGHTS")
# The asset pin that may stay unset.
U2_OPTIONAL_ASSETS = ("PRISM_U2_TOKENIZER_DIGEST",)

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
