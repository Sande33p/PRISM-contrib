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
  native chat template, with observation rows after the role header;
- the `nemotron_masked_alignment` loss;
- clean-context states.

Generation and the joint SFT objective live in their own modules
(`nemotron_generation` and `nemotron_joint_sft`) and are imported on first use.

Not done yet:

- The trainer cannot run adapter backends. `UnifiedTransformer` refuses
  `nemotron_diffusion` with a `NotImplementedError` that names
  `src.backends.factory.create_language_backend`, so `python src/train.py
  model=nemotron_diffusion_14b` stops when it builds the model. There is no
  fallback to another backbone.
- Loading the real weights and checking parity with the released code need a
  cluster node. Neither has been run.
- The thinking settings of the released chat template are unchecked, because
  the template was not available offline. The layout rules are tested on a
  ChatML fixture. If the real template breaks one of them, the first compile
  fails and names the rule.

## Environment

The released code runs only under transformers 5.0.x
(`SUPPORTED_TRANSFORMERS` in `src/backends/nemotron_code.py`). The default
AR stack keeps transformers 4.57, so this backend has its own environment,
locked in [`requirements/nemotron-tf5.lock.txt`](../../requirements/nemotron-tf5.lock.txt)
(Python 3.10, CPU). Under any other transformers version the backend raises
an `ImportError` that names the version it needs. Never upgrade the default
environment for it.

The lock covers only the CPU environment used for the tests above. An Aurora
environment takes torch from the frameworks module and needs its own tested
lock.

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

## Building the backend

Until the trainer can run adapter backends, build the backend from the same
Hydra preset through the factory, from the repository root in the
transformers-5 environment:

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
  tests/test_nemotron_masked_alignment.py tests/test_nemotron_env_lock.py
```

These tests need only the pinned code folder, never the weights. In the
default environment the model-backed tests skip with a reason that starts
with `BLOCKED:`. The option, preset and lock tests run in both environments,
except the check of the installed versions against the lock, which runs only
in the transformers-5 environment.
