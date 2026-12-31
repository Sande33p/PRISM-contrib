"""Stable backend discovery and metadata-only resolution; no execution imports."""

from collections.abc import Iterable, Mapping
from types import MappingProxyType

from .contracts import BackendDescriptor, _capability_set

# Vocabulary of every capability name the resolver understands. It is only a
# vocabulary: a backend supports exactly its own explicit subset below, so
# adding a name here never grants an existing backend anything.
_KNOWN_CAPABILITIES = frozenset(
    {
        "causal_forward",
        "autoregressive_generate",
        # Denoising training objective on masked answer rows (U2 v1 objective,
        # Nemotron masked alignment).
        "masked_diffusion_loss",
        # Clean causal CE plus block diffusion loss (Nemotron joint SFT).
        "joint_causal_diffusion_loss",
        # Native block diffusion text generation.
        "block_diffusion_generate",
        # Separately labeled causal decoding with diffusion weights; never an
        # AR control and never a diffusion success.
        "causal_diagnostic_generate",
        # Differentiable final normalized states for structured decoders.
        "clean_context_states",
    }
)

# Explicit per-backend subsets. hf_ar keeps exactly the two names it had when
# it aliased the whole (then two-name) vocabulary.
_LOCAL_AR_CAPABILITIES = frozenset({"causal_forward"})
_HF_AR_CAPABILITIES = frozenset({"causal_forward", "autoregressive_generate"})
_U2_NATIVE_CAPABILITIES = frozenset(
    {"masked_diffusion_loss", "block_diffusion_generate", "clean_context_states"}
)
_NEMOTRON_DIFFUSION_CAPABILITIES = frozenset(
    {
        "masked_diffusion_loss",
        "joint_causal_diffusion_loss",
        "block_diffusion_generate",
        "causal_diagnostic_generate",
        "clean_context_states",
    }
)

# Backends executed through ``src.backends.factory`` adapters rather than the
# AR paths of ``UnifiedTransformer``. Their assets come from backend-owned
# options, never from ``llm_backbone_id``.
_FACTORY_BACKENDS = frozenset({"u2_native", "nemotron_diffusion"})

# No mutable reference to the underlying registry is exposed. Dict insertion
# order is the public discovery order for contract version 1. Each entry keeps
# its status on its own line so independent backend changes merge cleanly.
_BACKENDS: Mapping[str, BackendDescriptor] = MappingProxyType(
    {
        "local_ar": BackendDescriptor("local_ar", capabilities=_LOCAL_AR_CAPABILITIES),
        "hf_ar": BackendDescriptor("hf_ar", capabilities=_HF_AR_CAPABILITIES),
        "u2_reference": BackendDescriptor("u2_reference", status="planned"),
        "u2_native": BackendDescriptor(
            "u2_native",
            capabilities=_U2_NATIVE_CAPABILITIES,
            status="existing",
        ),
        "nemotron_diffusion": BackendDescriptor(
            "nemotron_diffusion",
            capabilities=_NEMOTRON_DIFFUSION_CAPABILITIES,
            status="existing",
        ),
    }
)

for _descriptor in _BACKENDS.values():
    if not _descriptor.capabilities <= _KNOWN_CAPABILITIES:
        raise RuntimeError(f"Backend {_descriptor.name!r} declares an unknown capability")
del _descriptor


def known_capabilities() -> frozenset[str]:
    """Return the capability vocabulary (not any backend's support)."""
    return _KNOWN_CAPABILITIES


def has_execution_factory(name: str) -> bool:
    """Return whether an exact builtin name is executed through an adapter factory."""
    return describe_backend(name).name in _FACTORY_BACKENDS


def list_backends() -> tuple[str, ...]:
    """Return all builtin names in stable order, including planned backends."""
    return tuple(_BACKENDS)


def describe_backend(name: str) -> BackendDescriptor:
    """Return immutable metadata for an exact builtin name, even when planned.

    Raises ValueError for malformed or unknown names. No model is loaded.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("backend name must be a nonempty string")
    if name not in _BACKENDS:
        raise ValueError(f"Unknown backend {name!r}; available backends: {', '.join(_BACKENDS)}")
    return _BACKENDS[name]


def resolve_backend(
    *,
    backend: str | None = None,
    llm_backbone_id: str | None = None,
    contract_version: int = 1,
    required_capabilities: Iterable[str] = (),
) -> BackendDescriptor:
    """Validate selectors and return metadata for an existing backend.

    With no explicit backend, a nonempty ``llm_backbone_id`` selects ``hf_ar``;
    None or an empty string selects ``local_ar``. Explicit selectors must agree
    with that rule. Diffusion backends are only ever selected by explicit name
    and conflict with a nonempty ``llm_backbone_id``. The legacy
    weight-initialization field ``hf_model_id`` is intentionally not a selector
    or argument here.

    Only integer contract version 1 is supported. Requested capabilities must
    be an iterable of known names (not a bare string or mapping). Invalid input
    or an unsupported capability raises ValueError. Planned backends raise
    NotImplementedError after input validation, with no fallback.

    This does not construct a model, validate a model ID against a provider,
    check installed dependencies, or alter runtime routing.
    """
    if type(contract_version) is not int or contract_version != 1:
        raise ValueError(f"Unsupported contract_version {contract_version!r}; expected integer 1")
    if llm_backbone_id is not None and not isinstance(llm_backbone_id, str):
        raise ValueError("llm_backbone_id must be a string or None")

    requested = _capability_set(required_capabilities, field="required_capabilities")
    unknown = requested - _KNOWN_CAPABILITIES
    if unknown:
        raise ValueError(
            f"Unknown required_capabilities: {', '.join(sorted(unknown))}; "
            f"known capabilities: {', '.join(sorted(_KNOWN_CAPABILITIES))}"
        )

    selected = backend if backend is not None else ("hf_ar" if llm_backbone_id else "local_ar")
    descriptor = describe_backend(selected)
    if descriptor.status == "planned":
        raise NotImplementedError(f"Backend {selected!r} is planned and unavailable; no fallback")
    if selected == "hf_ar" and not llm_backbone_id:
        raise ValueError("backend 'hf_ar' requires a nonempty llm_backbone_id")
    if selected == "local_ar" and llm_backbone_id:
        raise ValueError(
            "backend 'local_ar' conflicts with a nonempty llm_backbone_id (selects 'hf_ar')"
        )
    if selected in _FACTORY_BACKENDS and llm_backbone_id:
        raise ValueError(
            f"backend {selected!r} conflicts with a nonempty llm_backbone_id; "
            "its assets come from backend_options"
        )

    unsupported = requested - descriptor.capabilities
    if unsupported:
        raise ValueError(
            f"Backend {selected!r} does not support required_capabilities: "
            f"{', '.join(sorted(unsupported))}"
        )
    return descriptor
