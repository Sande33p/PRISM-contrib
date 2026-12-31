"""Options and Hydra preset of the ``nemotron_diffusion`` backend (no model needed)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from unittest.mock import Mock

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from src.backends import factory
from src.backends.nemotron_options import (
    JOINT_SFT,
    MASKED_ALIGNMENT,
    NemotronOptions,
    SamplingOptions,
    parse_options,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "src" / "conf"
PRESET_FILE = CONF / "model" / "nemotron_diffusion_14b.yaml"
DIGEST = "sha256:" + "0123456789abcdef" * 4
ENV_VARS = ("PRISM_NEMOTRON_CODE_DIR", "PRISM_NEMOTRON_WEIGHTS_DIR")


def test_defaults_are_the_published_settings():
    parsed = parse_options({})
    assert parsed == NemotronOptions()
    assert (parsed.code_dir, parsed.weights_dir, parsed.tokenizer_digest) == (None, None, None)
    assert parsed.precision == "bfloat16"
    assert parsed.policy == MASKED_ALIGNMENT
    assert parsed.eps == 1e-3
    assert parsed.diffusion_coefficient == 0.3
    assert parsed.sampling == SamplingOptions(
        block_length=32, threshold=0.9, temperature=0.0, causal_context=True, use_cache=True
    )
    assert (parsed.max_sequence_rows, parsed.max_new_tokens) == (4096, 512)


def test_every_option_is_parsed():
    parsed = parse_options(
        {
            "code_dir": "code",
            "weights_dir": "weights",
            "tokenizer_digest": DIGEST,
            "precision": "float32",
            "policy": JOINT_SFT,
            "eps": 0.01,
            "diffusion_coefficient": 0.5,
            "sampling": {
                "block_length": 16,
                "threshold": 1,
                "temperature": 0.7,
                "causal_context": False,
                "use_cache": True,
            },
            "max_sequence_rows": 1024,
            "max_new_tokens": 64,
        }
    )
    assert parsed == NemotronOptions(
        code_dir="code",
        weights_dir="weights",
        tokenizer_digest=DIGEST,
        precision="float32",
        policy=JOINT_SFT,
        eps=0.01,
        diffusion_coefficient=0.5,
        sampling=SamplingOptions(16, 1.0, 0.7, False, True),
        max_sequence_rows=1024,
        max_new_tokens=64,
    )
    assert type(parsed.sampling.threshold) is float
    # A partial sampling mapping keeps the other published defaults.
    partial = parse_options({"sampling": {"threshold": 0.5}}).sampling
    assert partial == SamplingOptions(threshold=0.5)
    # The cache-free cross-check keeps the causal prefix.
    recompute = parse_options({"sampling": {"use_cache": False}}).sampling
    assert recompute == SamplingOptions(causal_context=True, use_cache=False)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"bogus": 1}, "unknown nemotron_diffusion option 'bogus'; allowed: code_dir"),
        ({"backbone_id": "x"}, "unknown nemotron_diffusion option 'backbone_id'"),
        ({"sampling": {"steps": 4}}, "unknown nemotron_diffusion option 'sampling.steps'"),
        ({"policy": "u2_masked_alignment"}, "option 'policy' must be one of"),
        ({"policy": None}, "option 'policy' must be one of"),
        ({"policy": ["nemotron_joint_sft"]}, "option 'policy' must be one of"),
        ({"precision": "float16"}, "option 'precision' must be one of"),
        ({"eps": 0}, r"option 'eps' must be in \(0, 1\)"),
        ({"eps": 1.0}, r"option 'eps' must be in \(0, 1\)"),
        ({"eps": True}, "option 'eps' must be a real number"),
        ({"eps": "0.001"}, "option 'eps' must be a real number"),
        ({"eps": math.nan}, "option 'eps' must be finite"),
        (
            {"diffusion_coefficient": 0.3},
            "option 'diffusion_coefficient' only applies to policy 'nemotron_joint_sft'",
        ),
        ({"policy": JOINT_SFT, "diffusion_coefficient": -0.5}, "must be >= 0"),
        ({"policy": JOINT_SFT, "diffusion_coefficient": math.inf}, "must be finite"),
        ({"tokenizer_digest": "abc"}, "option 'tokenizer_digest' must be 'sha256:"),
        ({"tokenizer_digest": "sha256:" + "A" * 64}, "option 'tokenizer_digest' must be"),
        ({"tokenizer_digest": 7}, "option 'tokenizer_digest' must be"),
        ({"sampling": ["block_length"]}, "option 'sampling' must be a mapping"),
        ({"sampling": {"block_length": 0}}, "'sampling.block_length' must be an integer >= 1"),
        ({"sampling": {"block_length": 32.0}}, "'sampling.block_length' must be an integer"),
        ({"sampling": {"threshold": 0.0}}, r"'sampling.threshold' must be in \(0, 1\]"),
        ({"sampling": {"threshold": 1.5}}, r"'sampling.threshold' must be in \(0, 1\]"),
        ({"sampling": {"temperature": -0.1}}, "'sampling.temperature' must be >= 0"),
        ({"sampling": {"causal_context": 1}}, "'sampling.causal_context' must be true or false"),
        ({"sampling": {"use_cache": "yes"}}, "'sampling.use_cache' must be true or false"),
        (
            {"sampling": {"use_cache": False, "causal_context": False}},
            "'sampling.use_cache' false recomputes the causal prefix in every forward, "
            "so it needs sampling.causal_context true",
        ),
        ({"max_sequence_rows": 1}, "option 'max_sequence_rows' must be an integer >= 2"),
        ({"max_new_tokens": 0}, "option 'max_new_tokens' must be an integer >= 1"),
        ({"max_new_tokens": True}, "option 'max_new_tokens' must be an integer"),
        ({"max_sequence_rows": 512}, r"'max_new_tokens' \(512\) leaves no room for a prompt"),
        ({"max_new_tokens": 48}, r"must be a multiple of sampling.block_length \(32\)"),
        (
            {"max_new_tokens": 48, "sampling": {"block_length": 16}, "max_sequence_rows": 48},
            "leaves no room",
        ),
        ({"code_dir": ""}, "option 'code_dir' must be a nonempty folder path or null"),
        ({"weights_dir": 3}, "option 'weights_dir' must be a nonempty folder path or null"),
        ({"weights_dir": "a\x00b"}, "option 'weights_dir' must be a nonempty folder path"),
    ],
)
def test_invalid_options_fail_precisely(options, message):
    with pytest.raises(ValueError, match=message):
        parse_options(options)


def test_options_must_be_a_mapping_with_string_keys():
    with pytest.raises(ValueError, match="option 'backend_options' must be a mapping"):
        parse_options(["precision"])
    with pytest.raises(ValueError, match="keys must be nonempty strings"):
        parse_options({1: "x"})


def test_per_request_sampling_overrides():
    options = parse_options({"sampling": {"threshold": 0.8}})
    assert options.sampling_with({}) == SamplingOptions(threshold=0.8)
    assert options.sampling_with({"temperature": 0.5, "block_length": 8}) == SamplingOptions(
        block_length=8, threshold=0.8, temperature=0.5
    )
    with pytest.raises(ValueError, match="unknown nemotron_diffusion option 'native.steps'"):
        options.sampling_with({"steps": 2})
    with pytest.raises(ValueError, match=r"'native.threshold' must be in \(0, 1\]"):
        options.sampling_with({"threshold": 2.0})
    with pytest.raises(ValueError, match="option 'native' must be a mapping"):
        options.sampling_with(None)
    with pytest.raises(ValueError, match="'native.use_cache' false .* needs native.causal_context"):
        options.sampling_with({"use_cache": False, "causal_context": False})
    cache_free = parse_options({"sampling": {"use_cache": False}})
    with pytest.raises(ValueError, match="needs native.causal_context true"):
        cache_free.sampling_with({"causal_context": False})


def test_factory_parses_through_the_backend_options_module():
    parsed = factory.parse_backend_options("nemotron_diffusion", {"precision": "float32"})
    assert parsed == NemotronOptions(precision="float32")
    assert factory.parse_backend_options("nemotron_diffusion", None) == NemotronOptions()
    with pytest.raises(ValueError, match="unknown nemotron_diffusion option 'root'"):
        factory.parse_backend_options("nemotron_diffusion", {"root": "x"})


def test_parsing_is_torch_free_and_touches_no_files():
    script = textwrap.dedent("""\
        import json
        import os
        import sys

        assert sys.flags.no_site
        sys.path.insert(0, sys.argv[1])
        forbidden = {"torch", "transformers", "tokenizers", "safetensors", "huggingface_hub",
                     "src.backends.nemotron_adapter", "src.backends.nemotron_code",
                     "src.backends.u2_options", "src.backends.u2_adapter"}

        def audit(event, args):
            if event == "import" and any(
                args[0] == name or args[0].startswith(name + ".") for name in forbidden
            ):
                raise AssertionError("forbidden import " + args[0])
            if event.startswith(("socket.", "urllib.")) or event == "subprocess.Popen":
                raise AssertionError("forbidden event " + event)
            if event == "open":
                path, mode, flags = args
                writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
                if bool(flags & writes) or not (
                    isinstance(path, str) and path.endswith((".py", ".pyc"))
                ):
                    raise AssertionError("forbidden open " + repr(path))

        from src.backends import factory

        sys.addaudithook(audit)
        parsed = factory.parse_backend_options(
            "nemotron_diffusion",
            {"code_dir": "missing/code", "weights_dir": "missing/weights", "precision": "float32"},
        )
        assert type(parsed).__name__ == "NemotronOptions"
        assert parsed.code_dir == "missing/code"
        try:
            factory.parse_backend_options("nemotron_diffusion", {"bogus": 1})
        except ValueError as error:
            assert "bogus" in str(error)
        else:
            raise AssertionError("an unknown option was accepted")
        loaded = sorted(
            name for name in sys.modules
            if any(name == f or name.startswith(f + ".") for f in forbidden)
        )
        print(json.dumps(loaded))
    """)
    with tempfile.TemporaryDirectory() as cwd:
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-c", script, str(ROOT)],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert list(Path(cwd).iterdir()) == []
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == []


def _compose(*overrides):
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        return compose(config_name="config", overrides=["model=nemotron_diffusion_14b", *overrides])


def test_preset_composes_with_null_asset_folders(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    cfg = _compose()
    model = cfg.model
    assert model.preset == "nemotron_diffusion_14b"
    assert model.backend == "nemotron_diffusion"
    assert model.backend_contract_version == 1
    assert model.backbone_id is None
    assert model.tokenizer_id is None
    assert model.freeze_backbone is True
    assert list(model.modalities) == ["text"]
    options = OmegaConf.to_container(model.backend_options, resolve=True)
    assert options["code_dir"] is None and options["weights_dir"] is None
    # The preset spells out exactly the published defaults.
    assert parse_options(options) == NemotronOptions()


def test_preset_reads_asset_folders_from_the_environment(monkeypatch):
    monkeypatch.setenv("PRISM_NEMOTRON_CODE_DIR", "staged/code")
    monkeypatch.setenv("PRISM_NEMOTRON_WEIGHTS_DIR", "staged/weights")
    options = OmegaConf.to_container(_compose().model.backend_options, resolve=True)
    parsed = parse_options(options)
    assert (parsed.code_dir, parsed.weights_dir) == ("staged/code", "staged/weights")


def test_preset_overrides_are_strict(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    from src.train import build_model_config

    cfg = _compose("model.backend_options.policy=nemotron_joint_sft")
    assert build_model_config(cfg).backend_options["policy"] == JOINT_SFT
    cfg = _compose("+model.backend_options.steps=4")
    with pytest.raises(ValueError, match="unknown nemotron_diffusion option 'steps'"):
        build_model_config(cfg)
    cfg = _compose("model.backend_options.max_new_tokens=40")
    with pytest.raises(ValueError, match="multiple of sampling.block_length"):
        build_model_config(cfg)
    cfg = _compose("model.backbone_id=allenai/OLMo-1B-hf")
    with pytest.raises(ValueError, match="conflicts with a nonempty llm_backbone_id"):
        build_model_config(cfg)


def _guard_ar_construction(monkeypatch, model_module):
    """Make every AR-only construction step fail loudly; return the guards."""
    import transformers

    built = {
        "TransformerBlock": Mock(side_effect=AssertionError("local stack built")),
        "TextEncoder": Mock(side_effect=AssertionError("text encoder built")),
        "load_cached_tokenizer": Mock(side_effect=AssertionError("tokenizer loaded")),
    }
    for name, mock in built.items():
        monkeypatch.setattr(model_module, name, mock)
    backbone = Mock(side_effect=AssertionError("AR backbone loaded"))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", backbone)
    return (*built.values(), backbone)


def test_preset_reaches_the_training_model_config_without_fallback(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    import src.model as model_module
    from src.backends import nemotron_adapter, nemotron_code
    from src.train import build_model_config

    model_config = build_model_config(_compose())
    assert model_config.backend == "nemotron_diffusion"
    assert model_config.backend_preset == "nemotron_diffusion_14b"
    assert model_config.llm_backbone_id is None
    assert model_config.llm_tokenizer_id is None
    assert parse_options(model_config.backend_options) == NemotronOptions()
    guards = _guard_ar_construction(monkeypatch, model_module)

    # The real adapter runs and its own error reaches the caller unchanged:
    # outside the transformers-5 environment the version gate, inside it the
    # missing code folder (the preset leaves both asset folders unset here).
    if nemotron_code.transformers_version() in nemotron_code.SUPPORTED_TRANSFORMERS:
        error, message = ValueError, "needs backend_options.code_dir; set PRISM_NEMOTRON_CODE_DIR"
    else:
        error, message = ImportError, r"needs transformers 5\.0\.x"
    with pytest.raises(error, match=message):
        model_module.UnifiedTransformer(model_config)

    # The model hands the parsed preset options to the adapter exactly once
    # and has no AR fallback when the adapter fails.
    calls = []
    failure = RuntimeError("adapter refused the build")

    def create_backend(options, *, preset, device, dtype):
        calls.append((options, preset, device, dtype))
        raise failure

    monkeypatch.setattr(nemotron_adapter, "create_backend", create_backend)
    with pytest.raises(RuntimeError) as raised:
        model_module.UnifiedTransformer(model_config)
    assert raised.value is failure
    assert calls == [(NemotronOptions(), "nemotron_diffusion_14b", None, None)]
    for mock in guards:
        mock.assert_not_called()


def test_a_model_config_without_the_preset_id_is_refused_before_the_adapter(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    import src.model as model_module
    from src.backends import nemotron_adapter
    from src.train import build_model_config

    model_config = build_model_config(_compose("model.preset=null"))
    assert model_config.backend == "nemotron_diffusion"
    assert model_config.backend_preset is None
    guards = _guard_ar_construction(monkeypatch, model_module)
    adapter = Mock(side_effect=AssertionError("adapter called"))
    monkeypatch.setattr(nemotron_adapter, "create_backend", adapter)
    with pytest.raises(ValueError, match="Backend 'nemotron_diffusion' requires a preset id"):
        model_module.UnifiedTransformer(model_config)
    for mock in (*guards, adapter):
        mock.assert_not_called()


def test_preset_has_no_local_paths():
    def leaves(node):
        if isinstance(node, dict):
            for value in node.values():
                yield from leaves(value)
        elif isinstance(node, list):
            for value in node:
                yield from leaves(value)
        else:
            yield node

    raw = OmegaConf.to_container(OmegaConf.load(PRESET_FILE), resolve=False)
    strings = [value for value in leaves(raw) if isinstance(value, str)]
    assert strings, "the preset should carry string settings"
    for value in strings:
        assert not value.startswith(("/", "~")), value
        assert "\\" not in value, value
    text = PRESET_FILE.read_text(encoding="utf-8")
    for fragment in ("/Users/", "/home/", "/private/", "/tmp/", "/lus/", "C:\\"):
        assert fragment not in text
    options = raw["backend_options"]
    assert options["code_dir"] == "${oc.env:PRISM_NEMOTRON_CODE_DIR,null}"
    assert options["weights_dir"] == "${oc.env:PRISM_NEMOTRON_WEIGHTS_DIR,null}"
