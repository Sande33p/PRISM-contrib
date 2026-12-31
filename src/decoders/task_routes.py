"""Typed names and test matrices for the M14 inputs, projectors and decoders.

The constants match the PR 14 specification: two diffusion backends, four
selected input paths, the projector option grid (Matrix B) and the three
structured task routes (Matrix C). The spec names Nemotron by its preset
``nemotron_diffusion_14b``; :data:`BACKEND_REGISTRY_NAMES` maps each spec name
to the backend registered in :mod:`src.backends.capabilities`.

This module defines no benchmark tasks or arms and imports nothing outside the
standard library (importing it still runs the ``src.decoders`` package import,
which loads torch and the decoder classes but not transformers).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from typing import Final

#: Spec backend names (each is also its model preset name).
BACKENDS: Final = ("u2_native", "nemotron_diffusion_14b")

#: The four selected input paths (Matrix A).
INPUTS: Final = ("siglip2", "intern_s2_397b", "cached_orbv3", "nt_2_5b")

#: The five named ``ModalityProjector`` MLP variants.
VARIANTS: Final = ("BASE", "W2X", "W4X", "D2X", "D4X")

#: The eight ``ModalityProjector`` normalization modes.
NORM_MODES: Final = (
    "none",
    "layernorm",
    "rmsnorm",
    "l2_token",
    "l2_sequence",
    "scale_only",
    "match_text_stats",
    "match_text_elemstats",
)

#: The three modality embedding placements.
EMBED_POSITIONS: Final = ("before_norm", "after_norm", "none")

#: ``(input, task, decoder)`` for the three task-specific decoders (Matrix C).
STRUCTURED_ROUTES: Final = (
    ("intern_s2_397b", "scits_forecast", "time_series"),
    ("cached_orbv3", "alm_edit", "crystal"),
    ("nt_2_5b", "dream_expr", "dna_expression"),
)

#: The decoder of every route that is not structured (Matrix A ends in text).
TEXT_DECODER: Final = "text"

#: Spec backend name -> registered backend name.
BACKEND_REGISTRY_NAMES: Final = MappingProxyType(
    {"u2_native": "u2_native", "nemotron_diffusion_14b": "nemotron_diffusion"}
)

#: Spec backend name -> model preset (``src/conf/model/<preset>.yaml``).
BACKEND_PRESETS: Final = MappingProxyType(
    {"u2_native": "u2_native", "nemotron_diffusion_14b": "nemotron_diffusion_14b"}
)

#: Input path -> the PRISM modality it feeds.
INPUT_MODALITIES: Final = MappingProxyType(
    {
        "siglip2": "image",
        "intern_s2_397b": "time_series",
        "cached_orbv3": "crystal",
        "nt_2_5b": "dna",
    }
)

_STRUCTURED_TASKS = frozenset(task for _, task, _ in STRUCTURED_ROUTES)
_STRUCTURED_DECODERS = frozenset(decoder for _, _, decoder in STRUCTURED_ROUTES)


def registry_name(backend: str) -> str:
    """Return the registered backend name for a spec backend name."""
    try:
        return BACKEND_REGISTRY_NAMES[backend]
    except KeyError:
        raise ValueError(f"backend must be one of {list(BACKENDS)}; got {backend!r}") from None


def preset_name(backend: str) -> str:
    """Return the model preset name for a spec backend name."""
    try:
        return BACKEND_PRESETS[backend]
    except KeyError:
        raise ValueError(f"backend must be one of {list(BACKENDS)}; got {backend!r}") from None


@dataclass(frozen=True, slots=True)
class TaskRoute:
    """One route from a selected input path through a task to an output decoder.

    A structured task or decoder is only legal on its own
    :data:`STRUCTURED_ROUTES` entry; any other task ends in the text decoder.
    """

    input: str
    task: str
    decoder: str

    def __post_init__(self) -> None:
        if self.input not in INPUTS:
            raise ValueError(f"input must be one of {list(INPUTS)}; got {self.input!r}")
        task = self.task
        if not isinstance(task, str) or not task or task != task.strip():
            raise ValueError("task must be a trimmed nonempty string")
        route = (self.input, task, self.decoder)
        if task in _STRUCTURED_TASKS or self.decoder in _STRUCTURED_DECODERS:
            if route not in STRUCTURED_ROUTES:
                raise ValueError(
                    f"structured route {route!r} must be one of {list(STRUCTURED_ROUTES)}"
                )
        elif self.decoder != TEXT_DECODER:
            raise ValueError(
                f"decoder must be {TEXT_DECODER!r} or a structured route's; got {self.decoder!r}"
            )

    @property
    def structured(self) -> bool:
        """Return True for a task-specific decoder route (Matrix C)."""
        return self.decoder != TEXT_DECODER


#: Structured task name -> its route.
STRUCTURED_TASK_ROUTES: Final = MappingProxyType(
    {task: TaskRoute(input_path, task, decoder) for input_path, task, decoder in STRUCTURED_ROUTES}
)


def matrix_a_pairs() -> tuple[tuple[str, str], ...]:
    """Return the eight ``(backend, input)`` primary pairs in product order."""
    return tuple(product(BACKENDS, INPUTS))


def matrix_b_options() -> tuple[tuple[str, str, str, str], ...]:
    """Return the 240 ``(backend, variant, norm_mode, embed_position)`` options."""
    return tuple(product(BACKENDS, VARIANTS, NORM_MODES, EMBED_POSITIONS))


def matrix_c_cases() -> tuple[tuple[str, str, str, str], ...]:
    """Return the six ``(backend, input, task, decoder)`` structured cases."""
    return tuple(
        (backend, input_path, task, decoder)
        for backend in BACKENDS
        for input_path, task, decoder in STRUCTURED_ROUTES
    )
