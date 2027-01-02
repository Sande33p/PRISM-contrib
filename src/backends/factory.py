"""Single execution factory for adapter-built language backends.

Importing this module imports no torch, transformers or adapter code. Each
backend with an execution factory names two lazily imported entry points in
its own modules:

* ``<options module>.parse_options(mapping) -> options``: a torch-free,
  strict parser of the backend-owned ``backend_options`` (unknown or
  contradictory keys raise ValueError naming the key);
* ``<adapter module>.create_backend(options, *, preset, device, dtype) ->
  LanguageBackend``: loads only local, pinned assets and never downloads.

Only the selected backend's modules are imported, and there is no fallback.
"""

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .capabilities import _FACTORY_BACKENDS, resolve_backend


@dataclass(frozen=True, slots=True)
class _EntryPoints:
    options_module: str
    adapter_module: str


_ENTRY_POINTS: Mapping[str, _EntryPoints] = MappingProxyType(
    {
        "u2_native": _EntryPoints(
            options_module="u2_options",
            adapter_module="u2_adapter",
        ),
        "nemotron_diffusion": _EntryPoints(
            options_module="nemotron_options",
            adapter_module="nemotron_adapter",
        ),
    }
)

if frozenset(_ENTRY_POINTS) != _FACTORY_BACKENDS:
    raise RuntimeError("factory entry points must match the factory backends")


def adapter_modules(name: str) -> tuple[str, str]:
    """Return the fully qualified options and adapter module names."""
    entry = _entry(name)
    return (f"{__package__}.{entry.options_module}", f"{__package__}.{entry.adapter_module}")


def _entry(name: str) -> _EntryPoints:
    if not isinstance(name, str) or name not in _ENTRY_POINTS:
        raise ValueError(
            f"backend {name!r} has no execution factory; "
            f"factory backends: {', '.join(_ENTRY_POINTS)}"
        )
    return _ENTRY_POINTS[name]


def _resolve(backend: str, contract_version: int) -> str:
    if not isinstance(backend, str) or backend not in _ENTRY_POINTS:
        raise ValueError(
            f"backend {backend!r} has no execution factory; "
            f"factory backends: {', '.join(_ENTRY_POINTS)}"
        )
    return resolve_backend(backend=backend, contract_version=contract_version).name


def parse_backend_options(
    backend: str, options: Mapping[str, Any] | None, *, contract_version: int = 1
) -> Any:
    """Strictly parse backend-owned options without importing torch."""
    name = _resolve(backend, contract_version)
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError("backend_options must be a mapping")
    for key in options:
        if not isinstance(key, str) or not key:
            raise ValueError(f"backend_options keys must be nonempty strings; got {key!r}")
    options_module, _ = adapter_modules(name)
    parser = importlib.import_module(options_module).parse_options
    return parser(MappingProxyType(dict(options)))


def create_language_backend(
    backend: str,
    options: Mapping[str, Any] | None,
    *,
    preset: str,
    contract_version: int = 1,
    device: Any = None,
    dtype: Any = None,
):
    """Build the selected backend through its adapter and check conformance."""
    name = _resolve(backend, contract_version)
    if not isinstance(preset, str) or not preset:
        raise ValueError("preset must be a nonempty string")
    parsed = parse_backend_options(name, options, contract_version=contract_version)
    _, adapter_module = adapter_modules(name)
    factory = importlib.import_module(adapter_module).create_backend
    built = factory(parsed, preset=preset, device=device, dtype=dtype)

    from .capabilities import describe_backend
    from .execution import BackendCapabilities, BackendIdentity, is_language_backend

    # Not isinstance(built, LanguageBackend): on Python 3.12+ that misses members an
    # nn.Module serves through __getattr__ (see is_language_backend).
    if not is_language_backend(built):
        raise TypeError(f"adapter for {name!r} did not return a LanguageBackend")
    identity = built.identity
    if not isinstance(identity, BackendIdentity) or identity.backend != name:
        raise TypeError(f"adapter for {name!r} returned a mismatched identity")
    if identity.preset != preset:
        raise TypeError(f"adapter for {name!r} returned identity for preset {identity.preset!r}")
    capabilities = built.capabilities
    if (
        not isinstance(capabilities, BackendCapabilities)
        or capabilities.names != describe_backend(name).capabilities
    ):
        raise TypeError(f"adapter for {name!r} does not match its registered capabilities")
    if type(built.input_width) is not int or built.input_width != identity.hidden_size:
        raise TypeError(f"adapter for {name!r} has an inconsistent input width")
    return built
