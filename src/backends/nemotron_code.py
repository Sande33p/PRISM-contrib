"""Pinned loader for the released Nemotron-Labs-Diffusion modeling code.

The released checkpoint ships its architecture as Python files next to the
weights. PRISM never fetches that code from the Hub and never uses
``trust_remote_code``. The adapter instead names a local folder that holds the
files of one reviewed revision. This module checks every file against the
SHA-256 recorded below and executes exactly the verified bytes under a private
package name, so a changed or partial folder fails before any of it runs.

Importing this module touches only the standard library. ``transformers`` and
``torch`` are imported by the released files themselves, when
:func:`load_released_code` runs.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
import re
import sys
import threading
import types
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

NEMOTRON_REPO_ID = "nvidia/Nemotron-Labs-Diffusion-14B"
NEMOTRON_REVISION = "f8c3e2c078e193599b8882d965b1001c456ba738"

CONFIGURATION_FILE = "configuration_nemotron_labs_diffusion.py"
MINISTRAL_FILE = "modeling_ministral.py"
MODELING_FILE = "modeling_nemotron_labs_diffusion.py"
CONFIG_FILE = "config.json"
GENERATION_CONFIG_FILE = "generation_config.json"

PINNED_CODE_SHA256: Mapping[str, str] = MappingProxyType(
    {
        CONFIGURATION_FILE: "2b18216e1b4e0d89b728c1c871744088a28004564f99009809294b39ec677b57",
        MINISTRAL_FILE: "021afd8a72e23c5bf3a309f9dc5f0a7771db2424c148be5ce2a2737bf4cb7d65",
        MODELING_FILE: "29d73c5709e90e3be3c7e537edb61a84fbb3dc1c286b1eaed42d899a3a4e4760",
    }
)
PINNED_CONFIG_SHA256: Mapping[str, str] = MappingProxyType(
    {
        CONFIG_FILE: "909d21d435993d75685cf2c70149d5f014ce55ffc69783be4faf5a912e3aea9f",
        GENERATION_CONFIG_FILE: "c400f11f0da87584559a2d375c997b79bddfcde336b4085c626c1921ae7dfb6e",
    }
)

# The checkpoint was saved with transformers 5.0.0, and that is the version
# the released code is tested with here. 4.57 fails inside the encoder call,
# and 5.2 no longer provides ``transformers.utils.generic.check_model_inputs``,
# which the released code imports. Widen this only after testing a version.
SUPPORTED_TRANSFORMERS = ((5, 0),)

# Each file imports only the files before it, through relative imports.
_LOAD_ORDER = (CONFIGURATION_FILE, MINISTRAL_FILE, MODELING_FILE)
_PACKAGE = f"_prism_nemotron_released_{NEMOTRON_REVISION[:12]}"
_LOCK = threading.Lock()
_LOADED: ReleasedNemotronCode | None = None


@dataclass(frozen=True, slots=True)
class ReleasedNemotronCode:
    """The three released modules, executed from verified bytes."""

    package: str
    configuration: ModuleType
    ministral: ModuleType
    modeling: ModuleType
    revision: str = NEMOTRON_REVISION

    @property
    def config_class(self) -> type:
        """Return ``NemotronLabsDiffusionConfig`` from the released code."""
        return self.configuration.NemotronLabsDiffusionConfig

    @property
    def model_class(self) -> type:
        """Return ``NemotronLabsDiffusionModel`` from the released code."""
        return self.modeling.NemotronLabsDiffusionModel


def transformers_version() -> tuple[int, ...] | None:
    """Return the installed transformers version without importing it."""
    try:
        text = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        return None
    match = re.match(r"(\d+)\.(\d+)", text)
    if match is None:
        raise ImportError(f"cannot parse the installed transformers version {text!r}")
    return int(match.group(1)), int(match.group(2))


def require_transformers() -> None:
    """Fail precisely when this environment cannot run the released code."""
    found = transformers_version()
    if found not in SUPPORTED_TRANSFORMERS:
        shown = "none" if found is None else ".".join(map(str, found))
        need = " or ".join(".".join(map(str, v)) + ".x" for v in SUPPORTED_TRANSFORMERS)
        raise ImportError(
            f"backend 'nemotron_diffusion' needs transformers {need} (found {shown}); "
            "run it from the separate transformers-5 environment, never by changing "
            "the default AR stack"
        )


def _read_verified(folder: Path, name: str, expected: str) -> bytes:
    path = folder / name
    if not path.is_file():
        raise FileNotFoundError(f"pinned Nemotron file {name} is missing from the code folder")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(
            f"{name} does not match Nemotron revision {NEMOTRON_REVISION[:12]}: "
            f"SHA-256 {digest[:16]}… != pinned {expected[:16]}…"
        )
    return data


def _folder(code_dir: str | os.PathLike[str]) -> Path:
    folder = Path(code_dir)
    if not folder.is_dir():
        raise FileNotFoundError("the Nemotron code folder does not exist")
    return folder


def verify_code_folder(code_dir: str | os.PathLike[str]) -> Mapping[str, str]:
    """Check the three released code files and return their digests."""
    folder = _folder(code_dir)
    for name in _LOAD_ORDER:
        _read_verified(folder, name, PINNED_CODE_SHA256[name])
    return PINNED_CODE_SHA256


def read_pinned_json(code_dir: str | os.PathLike[str], name: str) -> dict[str, Any]:
    """Return ``config.json`` or ``generation_config.json`` after its hash check.

    Only the pinned bytes are accepted, so a tampered configuration never
    reaches the transformers configuration parser.
    """
    if name not in PINNED_CONFIG_SHA256:
        raise ValueError(f"{name!r} is not a pinned Nemotron configuration file")
    data = _read_verified(_folder(code_dir), name, PINNED_CONFIG_SHA256[name])
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must hold a JSON object")
    return value


def _execute(folder: Path) -> ReleasedNemotronCode:
    sources = {name: _read_verified(folder, name, PINNED_CODE_SHA256[name]) for name in _LOAD_ORDER}
    package = types.ModuleType(_PACKAGE)
    package.__path__ = []  # submodules come only from the verified bytes below
    package.__package__ = _PACKAGE
    package.__spec__ = importlib.machinery.ModuleSpec(_PACKAGE, None, is_package=True)
    registered = [_PACKAGE]
    sys.modules[_PACKAGE] = package
    modules: dict[str, ModuleType] = {}
    try:
        for name in _LOAD_ORDER:
            fullname = f"{_PACKAGE}.{name.removesuffix('.py')}"
            origin = str(folder / name)
            spec = importlib.machinery.ModuleSpec(fullname, None, origin=origin)
            module = importlib.util.module_from_spec(spec)
            module.__file__ = origin
            sys.modules[fullname] = module
            registered.append(fullname)
            code = compile(sources[name], origin, "exec", dont_inherit=True)
            exec(code, module.__dict__)  # noqa: S102 - verified, pinned bytes only
            setattr(package, name.removesuffix(".py"), module)
            modules[name] = module
    except BaseException:
        for fullname in registered:
            sys.modules.pop(fullname, None)
        raise
    return ReleasedNemotronCode(
        package=_PACKAGE,
        configuration=modules[CONFIGURATION_FILE],
        ministral=modules[MINISTRAL_FILE],
        modeling=modules[MODELING_FILE],
    )


def load_released_code(code_dir: str | os.PathLike[str]) -> ReleasedNemotronCode:
    """Verify and execute the released code once per process.

    Any folder whose files pass the hash check holds the same bytes, so later
    calls verify their folder and then reuse the modules from the first call.
    """
    global _LOADED
    require_transformers()
    folder = _folder(code_dir)
    with _LOCK:
        if _LOADED is None:
            _LOADED = _execute(folder)
        else:
            verify_code_folder(folder)
        return _LOADED
