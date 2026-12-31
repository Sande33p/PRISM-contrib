"""Tests for the M14 typed routes and the Matrix A, B and C enumerations."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from itertools import product
from pathlib import Path
from typing import Any

import pytest
import yaml
from src.backends.capabilities import describe_backend, has_execution_factory, list_backends
from src.decoders import DECODERS
from src.decoders import task_routes as routes
from src.decoders.task_routes import TaskRoute
from src.modalities import Modality
from src.model import UnifiedTransformer
from src.modules.projector import ModalityProjector

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]


def _spec_block() -> dict[str, object]:
    """The PR 14 specification's code block, copied verbatim as the oracle."""
    backends = ("u2_native", "nemotron_diffusion_14b")
    inputs = ("siglip2", "intern_s2_397b", "cached_orbv3", "nt_2_5b")
    variants = ("BASE", "W2X", "W4X", "D2X", "D4X")
    norm_modes = (
        "none", "layernorm", "rmsnorm", "l2_token", "l2_sequence",
        "scale_only", "match_text_stats", "match_text_elemstats",
    )  # fmt: skip
    embed_positions = ("before_norm", "after_norm", "none")
    expected_pairs = set(product(backends, inputs))
    expected_options = set(product(backends, variants, norm_modes, embed_positions))
    assert len(expected_pairs) == 8
    assert len(expected_options) == 240
    structured_routes = (
        ("intern_s2_397b", "scits_forecast", "time_series"),
        ("cached_orbv3", "alm_edit", "crystal"),
        ("nt_2_5b", "dream_expr", "dna_expression"),
    )
    expected_structured = {(b, *route) for b, route in product(backends, structured_routes)}
    assert len(expected_structured) == 6
    assert len(expected_pairs) + len(expected_structured) == 14
    return {
        "backends": backends,
        "inputs": inputs,
        "variants": variants,
        "norm_modes": norm_modes,
        "embed_positions": embed_positions,
        "structured_routes": structured_routes,
        "pairs": expected_pairs,
        "options": expected_options,
        "structured": expected_structured,
    }


def test_constants_match_the_spec_block() -> None:
    spec = _spec_block()
    assert routes.BACKENDS == spec["backends"]
    assert routes.INPUTS == spec["inputs"]
    assert routes.VARIANTS == spec["variants"]
    assert routes.NORM_MODES == spec["norm_modes"]
    assert routes.EMBED_POSITIONS == spec["embed_positions"]
    assert routes.STRUCTURED_ROUTES == spec["structured_routes"]


def test_matrices_match_the_spec_sets_without_duplicates() -> None:
    spec = _spec_block()
    pairs, options, cases = (
        routes.matrix_a_pairs(),
        routes.matrix_b_options(),
        routes.matrix_c_cases(),
    )
    assert (len(pairs), len(options), len(cases)) == (8, 240, 6)
    assert set(pairs) == spec["pairs"] and len(set(pairs)) == 8
    assert set(options) == spec["options"] and len(set(options)) == 240
    assert set(cases) == spec["structured"] and len(set(cases)) == 6
    assert len(pairs) + len(cases) == 14
    # 120 options per backend.
    for backend in ("u2_native", "nemotron_diffusion_14b"):
        assert sum(option[0] == backend for option in options) == 120


def test_matrix_order_is_backend_major() -> None:
    assert routes.matrix_a_pairs()[:4] == tuple(
        ("u2_native", i) for i in ("siglip2", "intern_s2_397b", "cached_orbv3", "nt_2_5b")
    )
    assert routes.matrix_c_cases()[3] == (
        "nemotron_diffusion_14b", "intern_s2_397b", "scits_forecast", "time_series"
    )  # fmt: skip
    assert routes.matrix_b_options()[0] == ("u2_native", "BASE", "none", "before_norm")
    assert routes.matrix_b_options()[-1] == (
        "nemotron_diffusion_14b", "D4X", "match_text_elemstats", "none"
    )  # fmt: skip


def test_matrices_equal_the_ordered_spec_expectations() -> None:
    # Full ordered equality. The expectations come from the spec block's
    # literal tuples through explicit loops: backend outermost, then each
    # tuple in the spec's listed order.
    spec = _spec_block()

    def literal(name: str) -> tuple[Any, ...]:
        value = spec[name]
        assert isinstance(value, tuple)
        return value

    pairs: list[tuple[str, str]] = []
    options: list[tuple[str, str, str, str]] = []
    cases: list[tuple[str, str, str, str]] = []
    for backend in literal("backends"):
        for input_path in literal("inputs"):
            pairs.append((backend, input_path))
        for variant in literal("variants"):
            for norm_mode in literal("norm_modes"):
                for embed_position in literal("embed_positions"):
                    options.append((backend, variant, norm_mode, embed_position))
        for input_path, task, decoder in literal("structured_routes"):
            cases.append((backend, input_path, task, decoder))
    assert (len(pairs), len(options), len(cases)) == (8, 240, 6)
    assert routes.matrix_a_pairs() == tuple(pairs)
    assert routes.matrix_b_options() == tuple(options)
    assert routes.matrix_c_cases() == tuple(cases)


def test_structured_routes_match_pr21_task_decoder_routes() -> None:
    table = UnifiedTransformer.TASK_DECODER_ROUTES
    structured = {task: decoder for _, task, decoder in routes.STRUCTURED_ROUTES}
    for task, decoder in structured.items():
        assert table[task] == (decoder,)
        assert decoder in DECODERS
    # Every other PR #21 task ends in the text decoder, so the three structured
    # routes are exactly PR #21's non-text routes.
    for task, decoders in table.items():
        if task not in structured:
            assert decoders == (routes.TEXT_DECODER,)
    assert routes.TEXT_DECODER in DECODERS


def test_inputs_feed_the_spec_modalities() -> None:
    # Spec input table: image, time series, crystal and sequence (DNA) paths.
    assert dict(routes.INPUT_MODALITIES) == {
        "siglip2": "image",
        "intern_s2_397b": "time_series",
        "cached_orbv3": "crystal",
        "nt_2_5b": "dna",
    }
    assert set(routes.INPUT_MODALITIES) == set(routes.INPUTS)
    assert all(Modality(m) for m in routes.INPUT_MODALITIES.values())
    # PR #21's omnimodal preset selects intern_s2_397b for time series and
    # enables every structured route's modality.
    preset = yaml.safe_load((ROOT / "src/conf/model/prism_olmo_1b_omnimodal.yaml").read_text())
    assert preset["ts_projector"] == "intern_s2_397b"
    for input_path, _, _ in routes.STRUCTURED_ROUTES:
        assert routes.INPUT_MODALITIES[input_path] in preset["modalities"]


def test_projector_names_are_the_constructor_vocabulary() -> None:
    assert set(routes.VARIANTS) == set(ModalityProjector.VARIANT_MAP)
    assert set(routes.NORM_MODES) == ModalityProjector.VALID_NORM_MODES
    assert set(routes.EMBED_POSITIONS) == ModalityProjector.VALID_EMBED_POSITIONS


def test_every_projector_option_is_accepted_by_the_constructor() -> None:
    for variant, norm_mode, embed_position in product(
        routes.VARIANTS, routes.NORM_MODES, routes.EMBED_POSITIONS
    ):
        hidden_mult, num_layers = ModalityProjector.VARIANT_MAP[variant]
        projector = ModalityProjector(
            4,
            8,
            norm_mode=norm_mode,
            modality_embed_pos=embed_position,
            hidden_mult=hidden_mult,
            num_layers=num_layers,
        )
        assert (projector.norm_mode, projector.modality_embed_pos) == (norm_mode, embed_position)
        assert (projector.hidden_mult, projector.num_layers) == (hidden_mult, num_layers)
    with pytest.raises(ValueError, match="norm_mode"):
        ModalityProjector(4, 8, norm_mode="bogus")
    with pytest.raises(ValueError, match="modality_embed_pos"):
        ModalityProjector(4, 8, modality_embed_pos="bogus")


def test_backend_names_map_to_registered_backends_and_presets() -> None:
    assert dict(routes.BACKEND_REGISTRY_NAMES) == {
        "u2_native": "u2_native",
        "nemotron_diffusion_14b": "nemotron_diffusion",
    }
    for backend in routes.BACKENDS:
        name = routes.registry_name(backend)
        assert name in list_backends()
        assert has_execution_factory(name)
        assert describe_backend(name).status == "existing"
        preset = ROOT / "src" / "conf" / "model" / f"{routes.preset_name(backend)}.yaml"
        assert yaml.safe_load(preset.read_text())["backend"] == name
    for bad in ("nemotron_diffusion", "u2_reference", ""):
        with pytest.raises(ValueError, match="backend must be one of"):
            routes.registry_name(bad)
        with pytest.raises(ValueError, match="backend must be one of"):
            routes.preset_name(bad)


def test_task_routes() -> None:
    table = {
        task: (r.input, r.task, r.decoder) for task, r in routes.STRUCTURED_TASK_ROUTES.items()
    }
    assert table == {
        "scits_forecast": ("intern_s2_397b", "scits_forecast", "time_series"),
        "alm_edit": ("cached_orbv3", "alm_edit", "crystal"),
        "dream_expr": ("nt_2_5b", "dream_expr", "dna_expression"),
    }
    assert all(r.structured for r in routes.STRUCTURED_TASK_ROUTES.values())
    text_route = TaskRoute("nt_2_5b", "kegg_qa", "text")
    assert not text_route.structured
    with pytest.raises(dataclasses.FrozenInstanceError):
        text_route.task = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("route", "match"),
    [
        (("orbv3", "alm_edit", "crystal"), "input must be one of"),
        (("intern_s2_397b", "scits_forecast", "text"), "structured route"),
        (("siglip2", "alm_edit", "crystal"), "structured route"),
        (("nt_2_5b", "kegg_qa", "dna_expression"), "structured route"),
        (("siglip2", "caption", "image"), "decoder must be"),
        (("siglip2", "", "text"), "task must be"),
        (("siglip2", " caption", "text"), "task must be"),
    ],
)
def test_task_route_rejects_bad_routes(route: tuple[str, str, str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        TaskRoute(*route)


def test_new_m14_modules_import_lazily() -> None:
    code = (
        "import sys\n"
        "import src.frontend.observation, src.layout.plan, src.decoders.task_routes\n"
        "heavy = ('transformers', 'huggingface_hub', 'datasets', 'mattergen', 'pymatgen',\n"
        "         'torch_geometric', 'src.model', 'src.encoders', 'src.backends.u2_adapter',\n"
        "         'src.backends.nemotron_adapter', 'src.backends.u2_native')\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in heavy or m in heavy))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
