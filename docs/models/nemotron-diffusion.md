# Nemotron-Labs-Diffusion-14B backend (`nemotron_diffusion`)

The `nemotron_diffusion` backend runs the bidirectional text checkpoint
`nvidia/Nemotron-Labs-Diffusion-14B` at revision
`f8c3e2c078e193599b8882d965b1001c456ba738` as a frozen PRISM language
backbone. Projected observations enter as continuous input rows next to the
native token embeddings. The model is built by
`src/backends/nemotron_adapter.py` from local folders only. Nothing is
downloaded, and the vision-language checkpoint is never selected.

## Status

Tested on CPU with tiny models built in code, without the real weights:

- the strict preset options (`src/backends/nemotron_options.py`);
- the identity checks: the hash-pinned released code, `config.json`,
  `generation_config.json` and tokenizer files, plus the released shape
  (40 layers, width 5120, block 32, vocabulary 131072, mask token 100, EOS 11,
  `dlm_paradigm: bidirectional`);
- the layout: one compact, unpadded sequence per example, laid out by the
  pinned chat template (see [Layout and supported turns](#layout-and-supported-turns));
- the `nemotron_masked_alignment` loss;
- clean-context states;
- `UnifiedTransformer` built from the preset: it registers the backend's
  module as `language_backend`, and `forward()` (loss and loss components),
  structured outputs and `generate()` go through the backend.

Generation and the joint SFT objective live in their own modules
(`nemotron_generation` and `nemotron_joint_sft`) and are imported on first use.

Not done yet:

- The trainer cannot run adapter backends. `python src/train.py
  model=nemotron_diffusion_14b` raises a `NotImplementedError` right after it
  builds the model config, before any model, tokenizer or data setup. There
  is no fallback to another backbone.
- Loading the real weights and checking parity with the released code need a
  cluster node. Neither has been run.
- The layout is tested with the pinned chat template, but with a
  character-level fixture tokenizer. How the real `tokenizer.json` splits
  text at the template boundaries is unchecked. If it merges across one, the
  first compile fails and names the rule.

## Environment

The released code runs only under transformers 5.0.x
(`SUPPORTED_TRANSFORMERS` in `src/backends/nemotron_code.py`). The default
AR stack keeps transformers 4.57, so this backend has its own environment: a
complete PRISM environment plus the overlay
[`requirements/nemotron-tf5.nodeps.txt`](../../requirements/nemotron-tf5.nodeps.txt)
(transformers 5.0.0, huggingface-hub 1.32.0, hf_xet 1.6.0), installed with
`--no-deps`. Under any other transformers version the backend raises an
`ImportError` that names the version it needs. Never upgrade the default
environment for it.

On Aurora, build a default venv on its own `VENV_PATH` with
`tools/build_aurora_env.sh` (it takes torch from the frameworks module), then
install the overlay into it and run `python -m pip check` with the venv's
Python, as that script does. Do not use `uv pip check` in the venv: it reads
only the venv's own packages, so it reports most of the module's packages as
not installed. Do not expect a fixed number of conflicts. The venv also sees
the module's own packages, so the check reports conflicts it inherits from
them, and those vary with the module. To tell them apart from the overlay's,
run the same check before you install the overlay and keep its output. Lines
already there are inherited: the module's own inconsistencies and the
default build's `--no-deps` packages, which `tools/build_aurora_env.sh` also
ignores. Match lines on the package and the requirement it names, since the
installed version a line shows can change with the overlay. If the overlay
is already in, `python -m pip check` with only
`module load frameworks/2025.3.1` and no venv lists the module's own
conflicts; those are inherited too, and so are lines about the default
build's `--no-deps` packages (walrus and those in
`requirements/aurora-py3.12.nodeps.txt`).

Once the overlay is in, these new lines are expected and do not affect the
backend:

- huggingface-hub 1.32.0 asks for click>=8.4.2, for its `hf` command line.
  Keep the module's click 8.3.1, which its spin 0.17 needs. The backend reads
  local folders and never runs that command line.
- The module's vLLM 0.15.0+xpu requires `transformers<5,>=4.56.0`, which the
  overlay's transformers 5.0.0 does not meet. The backend never imports
  vLLM; use a default venv for vLLM work.

Any other new line is unexpected: look at it before you run the backend. If
transformers, huggingface-hub or hf_xet lacks one of its requirements (for
example typer-slim, tokenizers>=0.22.0,<=0.23.0 or httpx), the overlay is
incomplete; fix the venv first. The tests above ran only on CPU
(Python 3.10); the backend is not yet tested on Aurora.

## Assets

Download the pinned revision on the cluster, never on a laptop:

```bash
hf download nvidia/Nemotron-Labs-Diffusion-14B \
  configuration_nemotron_labs_diffusion.py modeling_ministral.py \
  modeling_nemotron_labs_diffusion.py config.json generation_config.json \
  model.safetensors tokenizer.json tokenizer_config.json \
  special_tokens_map.json chat_template.jinja \
  --revision f8c3e2c078e193599b8882d965b1001c456ba738 \
  --local-dir <nemotron folder>
```

Two environment variables tell the preset where the files are. Both can
point at the same folder.

| Variable | Files the backend reads |
|---|---|
| `PRISM_NEMOTRON_CODE_DIR` | the three `.py` files, `config.json`, `generation_config.json` |
| `PRISM_NEMOTRON_WEIGHTS_DIR` | `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `chat_template.jinja`, and `config.json` if present |

Every file except `model.safetensors` is checked against the pinned revision
each time the backend is built. Released code runs only after its hash
matches. The weights load strictly, so every key must match. The 27 GB file
is not hashed at load time, so check it once after staging. `sha256sum
model.safetensors` must print
`272e78c39809711139deb08024b4fe8e6af83ab1316c8514bdfa35d7c880a320`, and the
file is 27,012,190,712 bytes.

## Preset

`model=nemotron_diffusion_14b` (`src/conf/model/nemotron_diffusion_14b.yaml`)
holds the model-specific settings under `backend_options`. Unknown keys fail
and list the allowed ones, and contradictory settings fail with the key's name.

| Option | Preset value | Notes |
|---|---|---|
| `code_dir`, `weights_dir` | from the two variables | null when unset; the build then fails |
| `tokenizer_digest` | null | optional `sha256:<64 hex>` pin of the combined tokenizer digest |
| `precision` | `bfloat16` | or `float32` |
| `policy` | `nemotron_masked_alignment` | or `nemotron_joint_sft` |
| `eps` | 0.001 | masking probability `p = eps + (1 - eps) * t` |
| `diffusion_coefficient` | not set (0.3) | allowed only with `nemotron_joint_sft` |
| `sampling.*` | block 32, threshold 0.9, temperature 0, causal context, cache | `use_cache: false` needs `causal_context: true` |
| `max_sequence_rows` | 4096 | rows per compact sequence |
| `max_new_tokens` | 512 | a multiple of `sampling.block_length` |

## Layout and supported turns

Each example or prompt becomes one compact, unpadded sequence. It is laid out
by the pinned `chat_template.jinja` with its default settings, so thinking is
off:

- The sequence opens with `<|im_start|>system\n`, the system text (empty when
  there is no system turn) and `<|im_end|>\n`. There is no BOS row.
- System and user text is laid out verbatim.
- Every assistant header ends with an empty thinking block:
  `<|im_start|>assistant\n<think></think>`. This is also the generation
  prompt, so a target answer continues exactly the rows that generation
  starts from. The answer mask covers the answer text and `<|im_end|>` (EOS),
  and nothing else.
- The template trims assistant turns, so trailing whitespace is stripped from
  every assistant turn before the layout: `yo`, `yo ` and `yo\n` lay out the
  same. Leading whitespace stays.
- No assistant turn, whether target or history, may contain `<think>` or
  `</think>`. The compile or generate call fails up front and names the turn.
  Reasoning in a target would replace the empty block, so the answer would
  not continue the generation prompt. The template would drop reasoning in a
  history turn without notice. Remove reasoning before passing turns in.
- Turn text may not contain BOS, role, end-of-turn, mask or unknown tokens, or
  the private-use characters U+E000 and U+E001.
- Observation rows go immediately before the text of their turn. That is
  after the role header, and for an assistant turn after its empty thinking
  block. A target answer has no observations.
- If the template renders turn text in any other way, or tokenization changes
  across a template boundary, the call fails and names the rule.

The layout tests read the pinned `chat_template.jinja` from
`PRISM_NEMOTRON_CODE_DIR` and compare the layout with the template's own
rendering. When the file is missing, they skip with `BLOCKED:` by default
and fail when `PRISM_REQUIRE_NEMOTRON_NATIVE=1`.

## Building the backend

`UnifiedTransformer` builds the backend from the preset through
`src.backends.factory.create_language_backend`. Until the trainer can run
adapter backends, build it from the same Hydra preset through the factory
directly, from the repository root in the transformers-5 environment:

```bash
export PRISM_NEMOTRON_CODE_DIR=<nemotron folder>
export PRISM_NEMOTRON_WEIGHTS_DIR=<nemotron folder>
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
python - <<'EOF'
import os

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.backends.factory import create_language_backend

with initialize_config_dir(version_base=None, config_dir=os.path.abspath("src/conf")):
    cfg = compose(config_name="config", overrides=["model=nemotron_diffusion_14b"])
backend = create_language_backend(
    cfg.model.backend,
    OmegaConf.to_container(cfg.model.backend_options, resolve=True),
    preset=cfg.model.preset,
    device="cpu",  # untested on a GPU or XPU device
)
print(backend.identity)
EOF
```

Add overrides such as `model.backend_options.policy=nemotron_joint_sft` to the
`overrides` list. Once the trainer can run adapter backends, the same
overrides go on the `python src/train.py model=nemotron_diffusion_14b`
command line.

## Tests

From the repository root in the transformers-5 environment:

```bash
PRISM_NEMOTRON_CODE_DIR=<nemotron folder> \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
python -m pytest -q tests/test_nemotron_code.py tests/test_nemotron_modes.py \
  tests/test_nemotron_options.py tests/test_nemotron_adapter.py \
  tests/test_nemotron_layout.py tests/test_nemotron_clean_context.py \
  tests/test_nemotron_masked_alignment.py tests/test_nemotron_generation.py \
  tests/test_nemotron_joint_sft.py tests/test_nemotron_model_dispatch.py \
  tests/test_nemotron_env_lock.py
```

These tests need only the pinned code folder, never the weights. A test
whose prerequisite is missing skips with a reason that starts with
`BLOCKED:` by default, and fails when `PRISM_REQUIRE_NEMOTRON_NATIVE=1`, so a
native run cannot pass by skipping. In the default environment the
model-backed tests are blocked this way. The option, preset and overlay
tests run in both environments, except the check of the installed versions
against the overlay, which runs only in the transformers-5 environment.
