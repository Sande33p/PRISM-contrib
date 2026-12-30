"""Pinned PR #21 OLMo autoregressive comparison arm (selector ``olmo_pr21_ar``).

The selector resolves the benchmark's OLMo reference arm to the PR #21
implementation on its actual autoregressive path. The reviewed launcher,
``applications/omnimodal/launch_part1.py``, produces the Hydra overrides for
catalog variant ``PRISM-OMNIMODAL-1B-FROZEN``. This module composes them with
the ``exp=olmo_pr21_ar`` labels, checks every identity field against the pins
below, and resolves the backend through the existing ``hf_ar`` registry entry.
It does not change the generic backend resolver or the generic AR controls; the
only override it adds besides the labels is an explicit ``model.backend=hf_ar``,
so a run can never fall back to another backend.

Planning and execution are separate. ``resolve_olmo_pr21_ar`` and
``resolve_pr21_three_arm`` read metadata only; a snapshot check there without
shard hashes is labelled planning evidence. ``admit_olmo_pr21_ar`` is the
executable admission: it needs the checkpoint snapshot, hashes every pinned file
in it, shards included, and adds one more override,
``+model.backbone_snapshot=<snapshot>``, which binds every backbone load of the
run to that snapshot's revision and cache.

Records leave this module through ``private_record`` (exact, site paths
included) or ``public_record`` (site paths redacted, then checked by
``check_publishable``).

The three-model harness has its own selector, ``pr21_three_arm``. It plans the
OLMo, U2 and Nemotron arms without constructing or importing the diffusion
adapters, and it never gives a diffusion arm a 1B launch label.

Differences between the arms that cannot be avoided are stated, not hidden.
The OLMo arm trains the 16 special-token rows of its input table and of its
untied output head (row-masked, with zero weight decay) besides its projectors
and decoders; an arm that conditions through a learned query table trains that
table instead of token rows. ``parameter_report`` gives total, trainable and
active-per-forward counts by module so the classes can be compared, and records
an unknown active count as ``unavailable``.

Nothing here imports torch or transformers, and nothing downloads. Hydra and the
launcher are imported lazily. The checkpoint pins are the Hub metadata for the
pinned revision; they are checked against bytes only when a local snapshot is
supplied (``PRISM_OLMO_SNAPSHOT`` or ``snapshot_dir``). The reference runner
records what can be derived offline and raises ``NotImplementedError`` for
every output that needs the Phase 0 six-route OLMo probe on real assets.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib
import io
import ipaddress
import json
import os
import re
import struct
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, NoReturn

from src.backends import describe_backend, resolve_backend

REPO_ROOT: Final = Path(__file__).resolve().parents[2]

OLMO_PR21_AR: Final = "olmo_pr21_ar"
PR21_THREE_ARM: Final = "pr21_three_arm"
SNAPSHOT_ENV: Final = "PRISM_OLMO_SNAPSHOT"
# Binds every backbone load of a run to one verified snapshot (see
# ``admit_olmo_pr21_ar``). Only executable admission adds it; the presets, the
# catalog, the selector and planning never set it.
BINDING_KEY: Final = "model.backbone_snapshot"

PLANNING_STATUS: Final = (
    "PLANNING ONLY: sizes, git blob IDs and safetensors headers match the pins, but the "
    "weight shards were not hashed; this is incomplete evidence and admits no reference run"
)
VERIFIED_STATUS: Final = "verified: every pinned file, weight shards included, matches its digest"
ADMITTED_STATUS: Final = "admitted: every pinned file hashed; every backbone load bound to it"
SITE_DEFAULT: Final = "<site-default>"
PRIVATE_PATH: Final = "<private-path>"
SNAPSHOT_PLACEHOLDER: Final = f"<{SNAPSHOT_ENV}>"

LAUNCHER_PATH: Final = "applications/omnimodal/launch_part1.py"
LAUNCHER_MODULE: Final = "applications.omnimodal.launch_part1"
CATALOG_PATH: Final = "experiments/omnimodal_part1.yaml"
MIXTURE_PATH: Final = "src/conf/data/omnimodal_part1.yaml"
CONF_DIR: Final = "src/conf"
CHAT_TEMPLATE_PATH: Final = "src/data/chatml.py"

DEFAULT_PRESET: Final = "joint_6task_tulu3"
REFERENCE_SEED: Final = 42
PR21_SEEDS: Final = (42, 43, 44)
PR21_TASKS: Final = (
    "alm_core",
    "alm_edit",
    "scits_qa",
    "scits_forecast",
    "kegg_qa",
    "dream_expr",
)
TEXT_REPLAY_ROUTE: Final = "text_lm"
PHASE0_OLMO_ROUTES: Final = (*PR21_TASKS, TEXT_REPLAY_ROUTE)
PR21_PRESETS: Final = (
    "joint_6task_tulu3",
    "joint_6task_uniform",
    *(f"single_{task}" for task in PR21_TASKS),
    "pair_crystal",
    "pair_time_series",
    "pair_dna",
)

# A backend with any of these capabilities is a diffusion model. Capabilities,
# not registry status, decide this: a planned backend can become available.
DIFFUSION_CAPABILITIES: Final = frozenset(
    {"masked_diffusion_loss", "joint_causal_diffusion_loss", "block_diffusion_generate"}
)
AR_CAPABILITIES: Final = ("causal_forward", "autoregressive_generate")

# Run plumbing that may be added on top of the selector without changing the arm.
_EXTRA_OVERRIDE_ROOTS: Final = frozenset({"wandb", "hydra"})
# The one Hydra 1.3 setting that changes the job's working directory: when it is
# true, ``run_job`` changes into the run's output directory before calling
# ``train.main``. ``hydra.job`` set as a whole can carry it.
_CHDIR_KEY: Final = "hydra.job.chdir"
# The Hydra settings an admitted run may take as extra overrides: plain run
# plumbing that runs no code, sets no environment variable and keeps the
# working directory, each set to a plain value with no interpolation.
#   hydra.run.dir    where the run writes its outputs; the repository's
#                    launchers pass it, and with chdir false the run does not
#                    move there.
#   hydra.job.chdir  a plain false only, which keeps the working directory as
#                    unset does (checked first, by the round-o chdir rule).
# Every other Hydra setting is refused. Hydra acts on them when it starts,
# before train.main: hydra.callbacks are instantiated (a lazy callback can call
# os.chdir), the launcher and sweeper are instantiated, job_logging and
# hydra_logging go to logging.config.dictConfig (which can call a factory),
# job.env_set and job.env_copy set the environment, searchpath adds config
# sources, mode=MULTIRUN starts the sweeper, and output_subdir picks where
# Hydra writes its own files.
_HYDRA_PLUMBING: Final = frozenset({"hydra.run.dir", _CHDIR_KEY})
UNAVAILABLE: Final = "unavailable"
_MAX_SAFETENSORS_HEADER: Final = 100 * 1024 * 1024
_SAFETENSORS_ITEMSIZE: Final = MappingProxyType(
    {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1}
)
_GROUPED_CHILDREN: Final = ("encoders", "projectors", "decoders")
# An admitted snapshot path: no Hydra grammar, quoting or interpolation in it.
_SNAPSHOT_PATH: Final = re.compile(r"/[A-Za-z0-9._/-]+")
# Snapshot files ``from_pretrained`` may load as weights or apply as an adapter.
_LOADER_SUFFIXES: Final = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".index.json")
# ``${oc.env:VAR,default}``: the variable name is public; an absolute default is
# a site path.
_ENV_DEFAULT: Final = re.compile(r"\$\{oc\.env:([A-Za-z_][A-Za-z0-9_]*),([^{}]*)\}")
# A token ends at whitespace, ',', ';' or a quote, and so does a location.
_TOKEN_END: Final = re.compile(r"[\s,;'\"]")
# The start of a location: '/' or '~/' at the start of the string or after a
# separator. A location is an absolute or home-relative path with any number of
# leading slashes, and it runs to the end of its token (``_location_end``):
# brackets, '=', '&', '?', '#', '@' and ':' inside it do not end it, so no part
# of the token after its start goes unexamined. ':' is a separator, so a URI's
# scheme stays outside: 'file:///x' gives '///x', 's3://b/k' gives '//b/k' and
# 'file://user@[::1]/x' gives '//user@[::1]/x'. '?', '#' and '&' are
# separators too, so a location can start a URL's query or fragment, or follow
# a 'key=value&' in it. Every location is a site path; a public URL
# (``_PUBLIC_URL``) is matched before it and is not one.
_LOCATION: Final = re.compile(r"(?:^|(?<=[\s,;'\"=:(\[{?#&]))~?/")
# The start of a location inside a public URL's path: after '=' or ':' only.
# '&' is an ordinary path character there ('/a&/b'), and so is '~'
# ('/~user/x'); a doubled slash is part of the path ('/a//b').
_PATH_LOCATION: Final = re.compile(r"(?<=[=:])~?/")
# A location's leading '~' and slashes; a location needs something after them.
_LOCATION_LEAD: Final = re.compile(r"~?/+")
# A public URL: 'http' or 'https' in any letter case, with no letter, digit or
# '+.-' before it (that would make it part of another scheme), then '//', an
# authority and a path. The authority is optional user info (it cannot hold a
# '/', so it cannot hide a location), then a host: a plain name (letters and
# digits, Unicode ones included, '.', '-' and '_'; no '%', so no
# percent-encoded name; in JSON text a non-ASCII letter is a '\uXXXX' escape,
# or a surrogate pair of them, its backslash doubled at each further level of
# JSON, so the run of backslashes before its 'u' is a power of two: 1, 2, 4,
# 8. Any other run holds a literal backslash at some level of JSON (3, 6, 12
# for one, 5, 10 for two) and makes the host not public, which keeps the raw,
# serialized and decoded forms of one value on the same verdict.
# ``_is_public_host`` checks both, and that each escaped character is a letter
# or digit), an IPv4 address or a bracketed IPv6 address
# (``_is_public_host``; an RFC 6874 zone is written '%25<zone>'), then an
# optional numeric port. The authority must end where a path, query or
# fragment starts, at a bracket or '<>', at the end of a token or of the
# string. Anything else after the host ('=', '&', '~', '!', ...) makes the URL
# not public, and from its '//' on the token is a location, so 'https:///x',
# 'https://user@/x' and 'https://example.org=~/x' are not public URLs. This
# fails closed on prose too, an accepted cost of the strict authority: in
# 'see https://example.org!' the URL is not public, so the gate refuses it raw
# and it is published as 'see https:<private-path>'. Only the scheme,
# authority and path are public: the query and fragment are scanned like the
# text around the URL.
_PUBLIC_URL: Final = (
    r"(?<![A-Za-z0-9+.\-])(?i:https?)://"
    r"(?:[^\s/?#\[\]@,;'\"(){}]*@)?"
    r"(?:\[(?P<ipv6>[0-9A-Fa-f:.]+(?:%25[A-Za-z0-9._~\-]+)?)\]"
    r"|(?P<name>(?:[\w.\-]|\\+u[0-9A-Fa-f]{4})+))"
    r"(?::[0-9]*)?(?=[/?#()\[\]{}<>\s,;'\"]|\Z)"
    r"(?P<path>/[^\s?#,;'\"(){}\[\]]*)?"
)
# Public URLs and locations, a URL tried first wherever one starts: in free
# text and a URL's query or fragment (``_SCAN``), and in a URL's path
# (``_SCAN_PATH``).
_SCAN: Final = re.compile(f"(?P<url>{_PUBLIC_URL})|{_LOCATION.pattern}")
_SCAN_PATH: Final = re.compile(f"(?P<url>{_PUBLIC_URL})|{_PATH_LOCATION.pattern}")
# The bracket a location may give back at its end when it did not open it.
_OPENS: Final = MappingProxyType({")": "(", "]": "[", "}": "{"})
# A JSON '\uXXXX' escape in a host name, at any level of JSON: its run of
# backslashes and its UTF-16 code unit, in either letter case. The run is a
# power of two unless it holds a literal backslash (``_is_pure_escape``).
_HOST_ESCAPE: Final = re.compile(r"(\\+)u([0-9A-Fa-f]{4})")
# A JSON string escape at one level of JSON, wherever it is in a string
# (``_json_views``): '\"', '\\', '\/', '\b', '\f', '\n', '\r', '\t' or a
# '\uXXXX' in either letter case. Any other backslash is kept as it is.
_JSON_ESCAPE: Final = re.compile(r"\\(?:([\"\\/bfnrt])|u([0-9A-Fa-f]{4}))")
_JSON_SIMPLE_ESCAPES: Final = MappingProxyType(
    {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
)
# How many levels of JSON escapes ``_json_views`` decodes. A level that decodes
# an escape shortens the text, and a run of 2**k backslashes takes k + 1
# levels, so json.dumps's own output resolves long before this; text that still
# holds an escape after it is not resolved, and the gate refuses it.
_MAX_JSON_LEVELS: Final = 32
# A URI scheme at the start of a ``${oc.env:VAR,default}`` default.
_SCHEME: Final = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:")

PHASE0_PROBE: Final = (
    "the passing Phase 0 six-route OLMo probe (alm_core, alm_edit, scits_qa, "
    "scits_forecast, kegg_qa, dream_expr, plus the text_lm replay) run on the pinned "
    "checkpoint with real assets"
)


class OlmoPr21PinError(ValueError):
    """The request or the checkout does not match the pinned PR #21 OLMo arm."""


class OlmoPr21PublicationError(OlmoPr21PinError):
    """A record meant for publication still holds a private path."""


@dataclass(frozen=True)
class PinnedFile:
    """Expected size and digest of one checkpoint file."""

    size: int
    git_blob_sha1: str | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class CheckpointPin:
    """The pinned OLMo checkpoint: Hub id, revision, width and loader files."""

    model_id: str
    revision: str
    model_type: str
    hidden_size: int
    files: Mapping[str, PinnedFile]


@dataclass(frozen=True)
class TokenizerPin:
    """The repository tokenizer the OLMo arm must load, with its digests."""

    path: str
    vocab_size: int
    vocab_sha256: str
    files: Mapping[str, str]
    token_ids: Mapping[str, int]


@dataclass(frozen=True)
class OlmoArmPin:
    """Everything that identifies the PR #21 OLMo arm."""

    selector: str
    backend: str
    catalog: str
    experiment: str
    variant: str
    regime: str
    scale: str
    model_preset: str
    exp_config: str
    trainable_tokens: tuple[str, ...]
    modalities: tuple[str, ...]
    output_decoders: tuple[str, ...]
    embedding_width: int
    training: Mapping[str, Any]
    dense_modules: tuple[str, ...]
    checkpoint: CheckpointPin
    tokenizer: TokenizerPin


# Hub metadata for allenai/OLMo-1B-0724-hf at the pinned revision. Small files
# carry their git blob IDs and the shards their LFS sha256; these are checked
# against bytes only when a local snapshot is supplied.
OLMO_CHECKPOINT_PIN: Final = CheckpointPin(
    model_id="allenai/OLMo-1B-0724-hf",
    revision="d7cbab742d80589e714b1a2d7f838dcd21cbe143",
    model_type="olmo",
    hidden_size=2048,
    files=MappingProxyType(
        {
            "config.json": PinnedFile(
                size=609, git_blob_sha1="44a9d711d25bb69161bce576b89cbb3ec3ef4d6c"
            ),
            "generation_config.json": PinnedFile(
                size=115, git_blob_sha1="87396a6e474a274ae6434e8872ca35ba516d90af"
            ),
            "model.safetensors.index.json": PinnedFile(
                size=9252, git_blob_sha1="84cbda948fad36753c1aa2f138e3fb50c92c82aa"
            ),
            "model-00001-of-00002.safetensors": PinnedFile(
                size=4707070632,
                sha256="0c3e846f50db22b38cd06e3628b0bfe10f814e01217a5ac837dd2aa39ae18121",
            ),
            "model-00002-of-00002.safetensors": PinnedFile(
                size=412090496,
                sha256="0b45bdac8c7291f3b566d201ba39560d7d1696bbe43a6a0b50666c052c5b42a1",
            ),
        }
    ),
)

OLMO_TOKENIZER_PIN: Final = TokenizerPin(
    path="tokenizers/prism-olmo-1b-omnimodal",
    vocab_size=50308,
    vocab_sha256="5cda663263a6ce1a07828ca34633b33b972722ffe3739336b0dbad4f1aaf270d",
    files=MappingProxyType(
        {
            "tokenizer.json": "3557b87c25173714d4422a0d738831656e98430d25d923f8aa1b419957e86c98",
            "tokenizer_config.json": (
                "a26f0440a3ceccb4b52543d5bf49c743f7cfa56129cb7dbada52cd7559f1cb79"
            ),
            "special_tokens_map.json": (
                "185bca266ad2ac8d6353782004bee2270066cb789a328e63034281c4d58e4fc7"
            ),
        }
    ),
    token_ids=MappingProxyType(
        {
            "<|padding|>": 1,
            "<|endoftext|>": 50279,
            "<ts>": 50280,
            "<ts/>": 50281,
            "<dna_ref_start>": 50292,
            "<dna_ref_end>": 50293,
            "<dna_var_start>": 50294,
            "<dna_var_end>": 50295,
            "<crystal_start>": 50296,
            "<crystal_end>": 50297,
            **{f"[atoms_{index}]": 50298 + index for index in range(8)},
            "<|im_start|>": 50306,
            "<|im_end|>": 50307,
        }
    ),
)

OLMO_PR21_ARM: Final = OlmoArmPin(
    selector=OLMO_PR21_AR,
    backend="hf_ar",
    catalog=CATALOG_PATH,
    experiment="PRISM-OMNIMODAL-1B",
    variant="PRISM-OMNIMODAL-1B-FROZEN",
    regime="maximal_frozen",
    scale="1b",
    model_preset="prism_olmo_1b_omnimodal",
    exp_config=OLMO_PR21_AR,
    trainable_tokens=(
        "<crystal_start>",
        "<crystal_end>",
        *(f"[atoms_{index}]" for index in range(8)),
        "<|im_start|>",
        "<|im_end|>",
        "<dna_ref_start>",
        "<dna_ref_end>",
        "<dna_var_start>",
        "<dna_var_end>",
    ),
    modalities=("text", "dna", "time_series", "crystal"),
    output_decoders=("text", "time_series", "dna_expression", "crystal"),
    embedding_width=2048,
    training=MappingProxyType(
        {
            "batch_size": 1,
            "gradient_accumulation_steps": 4,
            "max_steps": 5000,
            "learning_rate": 5e-05,
            "lr_connector": 1e-04,
            "weight_decay": 0.01,
            "eval_every_n_steps": 250,
            "save_every_n_steps": 500,
            "freeze_llm": True,
            "freeze_vit": True,
            "freeze_connector": False,
            "lora_enabled": False,
        }
    ),
    dense_modules=("backbone",),
    checkpoint=OLMO_CHECKPOINT_PIN,
    tokenizer=OLMO_TOKENIZER_PIN,
)


@dataclass(frozen=True)
class TokenizerRecord:
    """Digests and token IDs read from the tokenizer files on disk."""

    path: str
    file_sha256: Mapping[str, str]
    vocab_size: int
    vocab_sha256: str
    token_ids: Mapping[str, int]


@dataclass(frozen=True)
class CheckpointRecord:
    """What a local snapshot of the pinned checkpoint was verified to contain."""

    snapshot: str
    revision: str
    refs_main: str
    weights_hashed: bool
    files: Mapping[str, Mapping[str, Any]]
    config: Mapping[str, Any]
    embeddings: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class OlmoPr21Resolution:
    """The resolved ``olmo_pr21_ar`` arm for one preset and seed."""

    selector: str
    backend: str
    backend_capabilities: tuple[str, ...]
    catalog: str
    experiment: str
    variant: str
    regime: str
    scale: str
    model_preset: str
    preset: str
    seed: int
    checkpoint_id: str
    checkpoint_revision: str
    tokenizer_id: str
    embedding_width: int
    launcher_cli: tuple[str, ...]
    selector_overrides: tuple[str, ...]
    extra_overrides: tuple[str, ...]
    hydra_cli: tuple[str, ...]
    choices: Mapping[str, str]
    trainable_tokens: tuple[str, ...]
    trainable_token_ids: tuple[int, ...]
    training: Mapping[str, Any]
    tokenizer: TokenizerRecord
    source_digests: Mapping[str, str]
    composed_config_json: str
    composed_config_sha256: str
    checkpoint_status: str
    checkpoint: CheckpointRecord | None

    def private_record(self) -> dict[str, Any]:
        """Return the exact resolution as plain JSON-compatible data.

        It holds the executable CLI and config as composed, site paths
        included. Keep it with the run and publish ``public_record`` instead.
        """
        record = _plain(self)
        assert isinstance(record, dict)
        return record

    def public_record(self) -> dict[str, Any]:
        """Return the resolution for publication: site paths redacted, then gated.

        Every override string and every leaf of the embedded config is
        redacted: an absolute ``${oc.env:VAR,<path>}`` default becomes
        ``<site-default>`` and any other absolute path ``<private-path>``. A
        path with repeated leading slashes is absolute, and a ``file:``, ``s3:``
        or other URI that is not ``http`` or ``https`` names a site location,
        so it keeps only its scheme (``file:<private-path>``). A path spelled
        with JSON escapes ('\\/', '\\u002f'), in a bare JSON string, an object
        or an override, is redacted where it is spelled. The config is
        published as ``public_config_json`` with its own digest,
        ``public_config_sha256``; ``private_config_sha256`` is the digest of the
        exact config, which this record does not hold. Nothing executable is
        changed.

        Raises:
            OlmoPr21PublicationError: a private path survived the redaction.
        """
        private = self.private_record()
        record = _redact_plain(
            {key: value for key, value in private.items() if not key.startswith("composed_")}, {}
        )
        record.update(_public_config(self.composed_config_json, self.composed_config_sha256, {}))
        check_publishable(record, private_roots=_private_roots(private))
        return record


@dataclass(frozen=True)
class OlmoPr21Admission:
    """An executable admission of one ``olmo_pr21_ar`` run.

    ``snapshot`` is the checkpoint snapshot every pinned file of which was
    hashed, and ``executable_cli`` is the resolution's CLI plus
    ``binding_overrides``, which bind every backbone load to that snapshot.
    Both hold site paths: publish ``public_record`` only.
    """

    resolution: OlmoPr21Resolution
    status: str
    snapshot: str
    binding_overrides: tuple[str, ...]
    executable_cli: tuple[str, ...]
    executable_config_json: str
    executable_config_sha256: str

    def private_record(self) -> dict[str, Any]:
        """Return the exact admission, site paths included. Never publish it."""
        record = _plain(self)
        assert isinstance(record, dict)
        record["resolution"] = self.resolution.private_record()
        return record

    def public_record(self) -> dict[str, Any]:
        """Return the admission for publication: site paths redacted, then gated.

        The snapshot path becomes ``<PRISM_OLMO_SNAPSHOT>``; the rest is
        redacted as ``OlmoPr21Resolution.public_record`` describes.

        Raises:
            OlmoPr21PublicationError: a private path survived the redaction.
        """
        private = self.private_record()
        named = {self.snapshot: SNAPSHOT_PLACEHOLDER}
        record = _redact_plain(
            {
                key: value
                for key, value in private.items()
                if not key.startswith("executable_config_") and key != "resolution"
            },
            named,
        )
        record.update(
            _public_config(self.executable_config_json, self.executable_config_sha256, named)
        )
        record["resolution"] = self.resolution.public_record()
        check_publishable(record, private_roots=_private_roots(private))
        return record


@dataclass(frozen=True)
class LauncherDryRun:
    """The reviewed launcher's ``--dry-run`` output, parsed."""

    argv: tuple[str, ...]
    variant: str
    preset: str
    preflight_ok: bool
    cli: tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkArm:
    """One arm of the three-model harness. Planning data only."""

    name: str
    backend: str
    objective: str
    generation: str
    required_capabilities: tuple[str, ...]
    launch_scale: str | None
    catalog_variant: str | None
    role: str


PR21_ARMS: Final = (
    BenchmarkArm(
        name=OLMO_PR21_AR,
        backend="hf_ar",
        objective="shifted_ce",
        generation="autoregressive_greedy",
        required_capabilities=AR_CAPABILITIES,
        launch_scale="1b",
        catalog_variant=OLMO_PR21_ARM.variant,
        role="reference",
    ),
    BenchmarkArm(
        name="u2_native",
        backend="u2_native",
        objective="masked_diffusion",
        generation="block_diffusion",
        required_capabilities=("masked_diffusion_loss", "block_diffusion_generate"),
        launch_scale=None,
        catalog_variant=None,
        role="contrast",
    ),
    BenchmarkArm(
        name="nemotron_diffusion_14b",
        backend="nemotron_diffusion",
        objective="nemotron_joint_sft",
        generation="block_diffusion",
        required_capabilities=("joint_causal_diffusion_loss", "block_diffusion_generate"),
        launch_scale=None,
        catalog_variant=None,
        role="contrast",
    ),
)
SENSITIVITY_RUNS: Final = (("nemotron_diffusion_14b", "nemotron_masked_alignment"),)


@dataclass(frozen=True)
class ThreeArmPlan:
    """The ``pr21_three_arm`` plan: arms, seeds, tasks and comparison cells."""

    selector: str
    preset: str
    arms: tuple[BenchmarkArm, ...]
    seeds: tuple[int, ...]
    tasks: tuple[str, ...]
    task_objectives: Mapping[str, str]
    task_weights: Mapping[str, float]
    runs: tuple[tuple[str, int], ...]
    cells: tuple[tuple[str, int, str], ...]
    contrasts: tuple[tuple[str, int, str], ...]
    sensitivity_runs: tuple[tuple[str, str], ...]
    olmo: Mapping[int, OlmoPr21Resolution]


@dataclass(frozen=True)
class ModuleParameterCount:
    """Parameter counts for one module of a constructed model.

    ``requires_grad`` counts every element of tensors with ``requires_grad``.
    ``trainable`` counts what the optimizer can change: a row-masked embedding
    table contributes only its unmasked rows. ``active_per_forward`` is the
    total for modules declared dense, 0 for modules without parameters and
    ``"unavailable"`` otherwise.
    """

    module: str
    total: int
    requires_grad: int
    trainable: int
    active_per_forward: int | str


def checkpoint_snapshot_from_env(environ: Mapping[str, str] | None = None) -> Path | None:
    """Return the snapshot directory named by ``PRISM_OLMO_SNAPSHOT``, if set."""
    value = (os.environ if environ is None else environ).get(SNAPSHOT_ENV, "").strip()
    return Path(value) if value else None


def is_diffusion_backend(name: str) -> bool:
    """Return True when the registry gives ``name`` any diffusion capability."""
    return bool(DIFFUSION_CAPABILITIES & describe_backend(name).capabilities)


def verify_tokenizer(
    tokenizer_dir: str | os.PathLike[str] | None = None,
    *,
    pin: TokenizerPin = OLMO_TOKENIZER_PIN,
) -> TokenizerRecord:
    """Check the tokenizer files' digests, vocabulary and pinned token IDs.

    Reads ``tokenizer.json`` as JSON; never imports a tokenizer library.

    Raises:
        OlmoPr21PinError: a file is missing or any digest, size or ID differs.
    """
    root = REPO_ROOT / pin.path if tokenizer_dir is None else Path(tokenizer_dir)
    if not root.is_dir():
        raise OlmoPr21PinError(f"tokenizer directory {_display(root)} does not exist")
    digests: dict[str, str] = {}
    for name, expected in pin.files.items():
        path = root / name
        if not path.is_file():
            raise OlmoPr21PinError(f"tokenizer file {name} is missing from {_display(root)}")
        actual = _sha256_file(path)
        if actual != expected:
            raise OlmoPr21PinError(
                f"tokenizer file {name} has sha256 {actual}; the pinned tokenizer has {expected}"
            )
        digests[name] = actual

    vocab = _tokenizer_vocab(json.loads((root / "tokenizer.json").read_text(encoding="utf-8")))
    if len(vocab) != pin.vocab_size:
        raise OlmoPr21PinError(
            f"tokenizer vocabulary has {len(vocab)} tokens; the pin needs {pin.vocab_size}"
        )
    fingerprint = _vocab_fingerprint(vocab)
    if fingerprint != pin.vocab_sha256:
        raise OlmoPr21PinError(
            f"tokenizer vocabulary sha256 is {fingerprint}; the pin needs {pin.vocab_sha256}"
        )
    wrong = {
        token: vocab.get(token) for token, tid in pin.token_ids.items() if vocab.get(token) != tid
    }
    if wrong:
        raise OlmoPr21PinError(f"pinned token IDs differ in the tokenizer: {wrong}")
    return TokenizerRecord(
        path=_display(root),
        file_sha256=MappingProxyType(digests),
        vocab_size=len(vocab),
        vocab_sha256=fingerprint,
        token_ids=MappingProxyType(dict(pin.token_ids)),
    )


def verify_checkpoint_snapshot(
    snapshot_dir: str | os.PathLike[str],
    *,
    pin: CheckpointPin = OLMO_CHECKPOINT_PIN,
    hash_weights: bool = False,
) -> CheckpointRecord:
    """Verify a local Hugging Face cache snapshot of the pinned checkpoint.

    The snapshot must sit in the cache layout
    ``models--<org>--<name>/snapshots/<revision>``. ``refs/main`` must name the
    pinned revision too: an unbound load by id resolves through it, and a bound
    run (see ``admit_olmo_pr21_ar``) keeps the check as a second guard. The
    snapshot may hold no weight or adapter file besides the pinned ones, since
    ``from_pretrained`` would prefer some of them, and ``refs/<revision>`` may not
    exist, since it would redirect a load by revision.

    Sizes and git blob IDs are always checked; the shards' sha256 only when
    ``hash_weights`` is True (it reads about 5 GB). Without it the record says
    ``weights_hashed=False``: planning evidence only, which admits no run. The
    embedding widths come from the safetensors headers. Nothing is downloaded.

    Raises:
        OlmoPr21PinError: anything differs from the pin.
    """
    snapshot = Path(snapshot_dir)
    if not snapshot.is_dir():
        raise OlmoPr21PinError(f"checkpoint snapshot {_display(snapshot)} is not a directory")
    repo_dir = "models--" + pin.model_id.replace("/", "--")
    if snapshot.parent.name != "snapshots" or snapshot.parent.parent.name != repo_dir:
        raise OlmoPr21PinError(
            f"checkpoint snapshot {_display(snapshot)} is not a Hugging Face cache snapshot of "
            f"{pin.model_id} (expected {repo_dir}/snapshots/{pin.revision}); training loads the "
            "model by id from that cache"
        )
    if snapshot.name != pin.revision:
        raise OlmoPr21PinError(
            f"checkpoint snapshot is revision {snapshot.name}; the pin is {pin.revision}"
        )
    refs_main = snapshot.parent.parent / "refs" / "main"
    if not refs_main.is_file():
        raise OlmoPr21PinError(
            f"{repo_dir}/refs/main is missing; training resolves the model through it"
        )
    ref = refs_main.read_text(encoding="utf-8").strip()
    if ref != pin.revision:
        raise OlmoPr21PinError(
            f"{repo_dir}/refs/main points at {ref}, not the pinned revision {pin.revision}; "
            "training would load a different checkpoint"
        )
    if (snapshot.parent.parent / "refs" / pin.revision).exists():
        raise OlmoPr21PinError(
            f"{repo_dir}/refs/{pin.revision} exists; it would redirect a load of the pinned "
            "revision to another snapshot"
        )
    unpinned = sorted(
        path.name
        for path in snapshot.iterdir()
        if path.name not in pin.files and _is_loader_file(path.name)
    )
    if unpinned:
        raise OlmoPr21PinError(
            f"checkpoint snapshot holds unpinned weight or adapter files {unpinned}; "
            "from_pretrained could load them instead of the pinned shards"
        )

    files: dict[str, dict[str, Any]] = {}
    for name, expected in pin.files.items():
        path = snapshot / name
        if not path.is_file():
            raise OlmoPr21PinError(f"checkpoint file {name} is missing from the snapshot")
        size = path.stat().st_size
        if size != expected.size:
            raise OlmoPr21PinError(
                f"checkpoint file {name} has {size} bytes; the pin has {expected.size}"
            )
        if hash_weights and expected.git_blob_sha1 is None and expected.sha256 is None:
            raise OlmoPr21PinError(
                f"the pin gives checkpoint file {name} no digest; a full check needs one"
            )
        entry: dict[str, Any] = {"size": size}
        if expected.git_blob_sha1 is not None:
            blob = git_blob_sha1(path)
            if blob != expected.git_blob_sha1:
                raise OlmoPr21PinError(
                    f"checkpoint file {name} has git blob {blob}; the pin has "
                    f"{expected.git_blob_sha1}"
                )
            entry["git_blob_sha1"] = blob
        if expected.sha256 is not None and hash_weights:
            digest = _sha256_file(path)
            if digest != expected.sha256:
                raise OlmoPr21PinError(
                    f"checkpoint file {name} has sha256 {digest}; the pin has {expected.sha256}"
                )
            entry["sha256"] = digest
        files[name] = entry

    config = _checkpoint_config(snapshot / "config.json", pin)
    embeddings = _embedding_shapes(snapshot, pin, tied=bool(config["tie_word_embeddings"]))
    return CheckpointRecord(
        snapshot=f"<{SNAPSHOT_ENV}>",
        revision=pin.revision,
        refs_main=ref,
        weights_hashed=hash_weights,
        files=MappingProxyType(files),
        config=MappingProxyType(config),
        embeddings=MappingProxyType(embeddings),
    )


def git_blob_sha1(path: str | os.PathLike[str]) -> str:
    """Return the git blob ID of a file (what the Hub reports for non-LFS files)."""
    file_path = Path(path)
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(b"blob %d\0" % file_path.stat().st_size)
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_olmo_pr21_ar(
    *,
    preset: str = DEFAULT_PRESET,
    seed: int = REFERENCE_SEED,
    regime: str = "maximal_frozen",
    scale: str = "1b",
    extra_overrides: Sequence[str] = (),
    catalog_path: str | os.PathLike[str] | None = None,
    snapshot_dir: str | os.PathLike[str] | None = None,
    hash_weights: bool = False,
    pin: OlmoArmPin = OLMO_PR21_ARM,
) -> OlmoPr21Resolution:
    """Resolve the ``olmo_pr21_ar`` selector to the pinned PR #21 OLMo arm.

    This is planning: its ``hydra_cli`` loads the backbone by id, unbound to any
    snapshot, so it admits no reference run. ``admit_olmo_pr21_ar`` does.

    Args:
        preset: a PR #21 benchmark mixture preset.
        seed: 42 for reference replication, or a matched repeat seed (43, 44).
        regime: must be ``maximal_frozen``; LoRA and smoke runs cannot fill the
            OLMo reference cells.
        scale: passed to the reviewed launcher, which accepts only ``1b``.
        extra_overrides: run plumbing only (``wandb.*`` or ``hydra.*``). Anything
            that changes the arm belongs to a separate corrected run.
        catalog_path: the catalog to read; defaults to the reviewed catalog.
        snapshot_dir: a local checkpoint snapshot; defaults to
            ``PRISM_OLMO_SNAPSHOT``. Without one the checkpoint check is BLOCKED.
        hash_weights: also hash the weight shards of the snapshot. Without it
            the status is ``PLANNING_STATUS``, incomplete evidence.
        pin: the arm's pins.

    Raises:
        OlmoPr21PinError: any field differs from the pin, or the request selects
            a diffusion model, another regime or another scale.
    """
    _check_request(pin, preset=preset, seed=seed, regime=regime)
    extras = _check_extra_overrides(extra_overrides)
    launcher = _load_launcher()
    catalog = REPO_ROOT / pin.catalog if catalog_path is None else Path(catalog_path)
    if not catalog.is_file():
        raise OlmoPr21PinError(f"catalog {_display(catalog)} does not exist")

    try:
        variant, merged, cli = launcher.build_hydra_overrides(
            preset=preset,
            regime=regime,
            seed=seed,
            scale=scale,
            catalog_path=catalog,
            mixture_path=REPO_ROOT / MIXTURE_PATH,
        )
        _, parent, _ = launcher.lookup_experiment(catalog, variant)
    except SystemExit as exc:
        raise OlmoPr21PinError(
            f"catalog {_display(catalog)} has no variant for regime {regime!r}"
        ) from exc
    except ValueError as exc:
        raise OlmoPr21PinError(f"the reviewed launcher rejected the request: {exc}") from exc
    if variant != pin.variant:
        raise OlmoPr21PinError(f"launcher resolved variant {variant!r}; the pin is {pin.variant!r}")
    parent_id = parent.get("id") if isinstance(parent, Mapping) else None
    if parent_id != pin.experiment:
        raise OlmoPr21PinError(
            f"variant {variant!r} belongs to {parent_id!r}; the pin is {pin.experiment!r}"
        )
    _check_launcher_overrides(merged, pin)
    launcher_cli = tuple(str(item) for item in cli)

    labels = (f"exp={pin.exp_config}",)
    selector_overrides = (*labels, f"model.backend={pin.backend}")
    hydra_cli = (*launcher_cli, *selector_overrides, *extras)
    source_config, choices = _compose((*launcher_cli, *labels, *extras))
    _check_composed(source_config, choices, pin, preset=preset, seed=seed)

    run_config, run_choices = _compose(hydra_cli)
    expected = copy.deepcopy(source_config)
    expected["model"]["backend"] = pin.backend
    if run_config != expected or run_choices != choices:
        raise OlmoPr21PinError(
            "the selector's overrides changed more than model.backend; the arm must stay the "
            "PR #21 configuration"
        )
    model = run_config["model"]
    descriptor = resolve_backend(
        backend=model["backend"],
        llm_backbone_id=model["backbone_id"],
        contract_version=model["backend_contract_version"],
        required_capabilities=AR_CAPABILITIES,
    )
    if descriptor.name != pin.backend or is_diffusion_backend(descriptor.name):
        raise OlmoPr21PinError(f"selector resolved backend {descriptor.name!r}, not {pin.backend}")

    tokenizer = verify_tokenizer(REPO_ROOT / model["tokenizer_id"], pin=pin.tokenizer)
    snapshot = snapshot_dir if snapshot_dir is not None else checkpoint_snapshot_from_env()
    checkpoint: CheckpointRecord | None = None
    if snapshot is None:
        status = (
            f"BLOCKED: {SNAPSHOT_ENV} is not set; the checkpoint width, digests and refs/main "
            "are unverified (the pins are Hub metadata)"
        )
    else:
        checkpoint = verify_checkpoint_snapshot(
            snapshot, pin=pin.checkpoint, hash_weights=hash_weights
        )
        status = VERIFIED_STATUS if checkpoint.weights_hashed else PLANNING_STATUS

    composed_json = _config_json(run_config)
    training_node = run_config["training"]
    training = {key: training_node[key] for key in pin.training}
    for key in ("scheduler_type", "warmup_steps", "min_lr_ratio"):
        if key in training_node:
            training[key] = training_node[key]
    return OlmoPr21Resolution(
        selector=pin.selector,
        backend=descriptor.name,
        backend_capabilities=tuple(sorted(descriptor.capabilities)),
        catalog=_display(catalog),
        experiment=pin.experiment,
        variant=variant,
        regime=regime,
        scale=scale,
        model_preset=choices["model"],
        preset=preset,
        seed=seed,
        checkpoint_id=model["backbone_id"],
        checkpoint_revision=model["backbone_revision"],
        tokenizer_id=model["tokenizer_id"],
        embedding_width=pin.embedding_width,
        launcher_cli=launcher_cli,
        selector_overrides=selector_overrides,
        extra_overrides=extras,
        hydra_cli=hydra_cli,
        choices=MappingProxyType(dict(choices)),
        trainable_tokens=pin.trainable_tokens,
        trainable_token_ids=tuple(tokenizer.token_ids[token] for token in pin.trainable_tokens),
        training=MappingProxyType(training),
        tokenizer=tokenizer,
        source_digests=MappingProxyType(_source_digests(catalog, choices)),
        composed_config_json=composed_json,
        composed_config_sha256=hashlib.sha256(composed_json.encode("utf-8")).hexdigest(),
        checkpoint_status=status,
        checkpoint=checkpoint,
    )


def admit_olmo_pr21_ar(
    *,
    preset: str = DEFAULT_PRESET,
    seed: int = REFERENCE_SEED,
    regime: str = "maximal_frozen",
    scale: str = "1b",
    extra_overrides: Sequence[str] = (),
    catalog_path: str | os.PathLike[str] | None = None,
    snapshot_dir: str | os.PathLike[str] | None = None,
    pin: OlmoArmPin = OLMO_PR21_ARM,
) -> OlmoPr21Admission:
    """Admit one ``olmo_pr21_ar`` run for execution.

    Resolves the arm as ``resolve_olmo_pr21_ar`` does, but the snapshot is
    required and every pinned file in it is hashed, weight shards included.
    The executable CLI is the resolution's ``hydra_cli`` plus
    ``+model.backbone_snapshot=<snapshot>``. Every backbone load of the run, in
    one process or on any distributed rank, then reads that revision from that
    snapshot's cache, never the process's default cache or ``refs/main``. The
    composed run config must differ from the resolution's in that key alone.

    The admission holds when it is made: the snapshot must stay unchanged
    until the run has loaded it.

    The run must start in the repository root and stay there: the verified
    tokenizer is a path relative to it. So no extra override may set
    ``hydra.job.chdir`` to anything but a plain ``false``, or set ``hydra.job``
    as a whole, and the composed run must leave ``hydra.job.chdir`` unset or
    false. Hydra's own hooks act before ``train.main`` too, and a lazy callback
    can change the working directory there. So an extra override under hydra
    may set only plain run plumbing (``hydra.run.dir`` to a plain value with no
    interpolation, or that plain false chdir), and the composed run must leave
    ``hydra.callbacks`` and ``hydra.job.env_set`` empty. Planning
    (``resolve_olmo_pr21_ar``) checks none of this, as it executes nothing.

    Args:
        preset: as for ``resolve_olmo_pr21_ar``.
        seed: as for ``resolve_olmo_pr21_ar``.
        regime: as for ``resolve_olmo_pr21_ar``.
        scale: as for ``resolve_olmo_pr21_ar``.
        extra_overrides: as for ``resolve_olmo_pr21_ar``, and none may change
            the working directory or set a Hydra hook.
        catalog_path: as for ``resolve_olmo_pr21_ar``.
        snapshot_dir: the checkpoint snapshot the run loads; defaults to
            ``PRISM_OLMO_SNAPSHOT``.
        pin: the arm's pins.

    Raises:
        OlmoPr21PinError: there is no snapshot (BLOCKED), a file differs from
            its pin, the run could change its working directory, Hydra's own
            hooks would act before the run, or the binding would change
            anything but the backbone load.
    """
    source = snapshot_dir if snapshot_dir is not None else checkpoint_snapshot_from_env()
    if source is None:
        raise OlmoPr21PinError(
            f"BLOCKED: {SNAPSHOT_ENV} is not set; a reference run needs the checkpoint snapshot "
            "it loads, hashed in full"
        )
    snapshot = os.path.abspath(os.fspath(source))
    if not _SNAPSHOT_PATH.fullmatch(snapshot):
        raise OlmoPr21PinError(
            "the checkpoint snapshot path may hold only letters, digits and '._-/'; it is "
            "passed as a Hydra override value, which must parse back unchanged"
        )
    _refuse_working_directory_change(extra_overrides, pin)
    resolution = resolve_olmo_pr21_ar(
        preset=preset,
        seed=seed,
        regime=regime,
        scale=scale,
        extra_overrides=extra_overrides,
        catalog_path=catalog_path,
        snapshot_dir=snapshot,
        hash_weights=True,
        pin=pin,
    )
    if resolution.checkpoint is None or not resolution.checkpoint.weights_hashed:
        raise OlmoPr21PinError(
            "the checkpoint snapshot was not hashed in full; nothing is admitted"
        )

    binding = (f"+{BINDING_KEY}={snapshot}",)
    executable_cli = (*resolution.hydra_cli, *binding)
    config, choices, hydra_node = _compose_with_hydra(executable_cli)
    # Checked again on the composed run, whatever set it: the catalog and the
    # config tree included. Unset means false, as src/train.py declares
    # version_base 1.2.
    chdir = _lookup(hydra_node, _CHDIR_KEY.split(".", 1)[1])
    if chdir is not None and chdir is not False:
        shown = "" if chdir is _MISSING else f"={chdir!r}"
        raise OlmoPr21PinError(
            _working_directory_refusal(f"the composed run's {_CHDIR_KEY}{shown}", pin)
        )
    # Hydra's own hooks whose default is empty, also checked on the composed
    # run: callbacks are instantiated when Hydra starts, and job.env_set sets
    # the environment before train.main runs.
    for name in ("callbacks", "job.env_set"):
        hook = _lookup(hydra_node, name)
        if hook is not _MISSING and hook not in (None, {}):
            raise OlmoPr21PinError(
                _hydra_hook_refusal(f"the composed run's hydra.{name}={hook!r}", pin)
            )
    executable_json = _config_json(config)
    model = config.get("model")
    bound = model.pop(BINDING_KEY.split(".", 1)[1], _MISSING) if isinstance(model, dict) else None
    if (
        bound != snapshot
        or choices != dict(resolution.choices)
        or _config_json(config) != resolution.composed_config_json
    ):
        raise OlmoPr21PinError(
            f"+{BINDING_KEY} must set the snapshot path exactly and change nothing else; the "
            "bound run would differ from the resolved arm"
        )
    return OlmoPr21Admission(
        resolution=resolution,
        status=ADMITTED_STATUS,
        snapshot=snapshot,
        binding_overrides=binding,
        executable_cli=executable_cli,
        executable_config_json=executable_json,
        executable_config_sha256=hashlib.sha256(executable_json.encode("utf-8")).hexdigest(),
    )


def launcher_dry_run(
    *,
    preset: str = DEFAULT_PRESET,
    seed: int = REFERENCE_SEED,
    regime: str = "maximal_frozen",
    scale: str = "1b",
) -> LauncherDryRun:
    """Run the reviewed launcher's ``--dry-run`` in-process and parse its output."""
    launcher = _load_launcher()
    argv: tuple[str, ...] = ("--dry-run", "--preset", preset, "--regime", regime)
    argv = (*argv, "--seed", str(seed), "--scale", scale)
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            code = launcher.main(list(argv))
    except SystemExit as exc:
        raise OlmoPr21PinError(f"launcher dry run exited with {exc.code!r}") from exc
    except ValueError as exc:
        raise OlmoPr21PinError(f"the reviewed launcher rejected the dry run: {exc}") from exc
    if code != 0:
        raise OlmoPr21PinError(f"launcher dry run returned {code}")
    return parse_launcher_dry_run(buffer.getvalue(), argv=argv)


def parse_launcher_dry_run(text: str, *, argv: Sequence[str] = ()) -> LauncherDryRun:
    """Parse the launcher's dry-run output: a header line, then indented overrides."""
    lines = text.splitlines()
    header = None
    if lines:
        header = re.fullmatch(r"variant=(\S+) preset=(\S+) preflight_ok=(True|False)", lines[0])
    if header is None:
        raise OlmoPr21PinError("launcher dry-run output has no 'variant=... preset=...' header")
    items = lines[1:]
    if not all(line.startswith("  ") and len(line) > 2 for line in items):
        raise OlmoPr21PinError("launcher dry-run output has an unindented override line")
    return LauncherDryRun(
        argv=tuple(argv),
        variant=header.group(1),
        preset=header.group(2),
        preflight_ok=header.group(3) == "True",
        cli=tuple(line[2:] for line in items),
    )


def resolve_pr21_three_arm(
    *,
    preset: str = DEFAULT_PRESET,
    seeds: Sequence[int] = PR21_SEEDS,
    arms: Sequence[BenchmarkArm] = PR21_ARMS,
) -> ThreeArmPlan:
    """Plan the three-model harness (selector ``pr21_three_arm``).

    Resolves the OLMo arm once per seed through ``resolve_olmo_pr21_ar`` and
    checks the diffusion arms only against the backend registry. It never
    constructs or imports a model or adapter. The plan is metadata only: each
    OLMo run is admitted separately through ``admit_olmo_pr21_ar``.

    Raises:
        OlmoPr21PinError: an arm, seed, task or preset differs from the plan, or a
            diffusion arm carries a 1B launch label.
    """
    seed_tuple = tuple(seeds)
    if seed_tuple != PR21_SEEDS:
        raise OlmoPr21PinError(f"the PR #21 benchmark uses seeds {PR21_SEEDS}, not {seed_tuple}")
    arm_tuple = tuple(arms)
    if tuple(arm.name for arm in arm_tuple) != tuple(arm.name for arm in PR21_ARMS):
        raise OlmoPr21PinError("the three-model harness needs exactly the PR #21 arms, in order")
    for arm in arm_tuple:
        _check_arm(arm)

    tasks, objectives, weights = _mixture_tasks(preset)
    runs = tuple(product((arm.name for arm in arm_tuple), seed_tuple))
    cells = tuple((arm, seed, task) for arm, seed in runs for task in tasks)
    contrasts = tuple(cell for cell in cells if cell[0] != arm_tuple[0].name)
    olmo = {seed: resolve_olmo_pr21_ar(preset=preset, seed=seed) for seed in seed_tuple}
    return ThreeArmPlan(
        selector=PR21_THREE_ARM,
        preset=preset,
        arms=arm_tuple,
        seeds=seed_tuple,
        tasks=tasks,
        task_objectives=MappingProxyType(objectives),
        task_weights=MappingProxyType(weights),
        runs=runs,
        cells=cells,
        contrasts=contrasts,
        sensitivity_runs=SENSITIVITY_RUNS,
        olmo=MappingProxyType(olmo),
    )


def parameter_report(
    model: Any, *, dense_modules: Iterable[str] = ()
) -> tuple[ModuleParameterCount, ...]:
    """Count total, trainable and active-per-forward parameters by module.

    Rows cover each top-level child of ``model``, with ``encoders``,
    ``projectors`` and ``decoders`` split by entry, then a final ``<all>`` row.
    A container keeps its own row only for parameters none of its entries own.
    Shared parameters are counted once, under the first module that owns them.
    Embedding tables masked by ``configure_trainable_token_embeddings`` count
    only their trainable rows as trainable. A module's active count is its
    total when it is listed in ``dense_modules`` (every parameter is used in
    every forward; for a dense transformer this counts its full embedding
    tables, the usual convention), 0 when it has no parameters, and
    ``"unavailable"`` otherwise.
    """
    dense = set(dense_modules)
    masked = _row_masked_tables(model)
    seen_modules: set[int] = set()
    seen_params: set[int] = set()
    rows: list[ModuleParameterCount] = []
    for name, child in _report_modules(model):
        if id(child) in seen_modules:
            continue
        seen_modules.add(id(child))
        total = requires_grad = trainable = 0
        for param in child.parameters():
            if id(param) in seen_params:
                continue
            seen_params.add(id(param))
            numel = int(param.numel())
            total += numel
            if param.requires_grad:
                requires_grad += numel
                trainable += masked.get(id(param), numel)
        if name in _GROUPED_CHILDREN and total == 0:
            continue
        is_dense = name in dense or name.split(".")[0] in dense
        active: int | str = total if is_dense or total == 0 else UNAVAILABLE
        rows.append(ModuleParameterCount(name, total, requires_grad, trainable, active))

    for param in model.parameters():
        if id(param) not in seen_params:
            raise OlmoPr21PinError("a parameter is not owned by any reported module")
    actives = [row.active_per_forward for row in rows]
    all_active: int | str = (
        sum(value for value in actives if isinstance(value, int))
        if all(isinstance(value, int) for value in actives)
        else UNAVAILABLE
    )
    rows.append(
        ModuleParameterCount(
            "<all>",
            sum(row.total for row in rows),
            sum(row.requires_grad for row in rows),
            sum(row.trainable for row in rows),
            all_active,
        )
    )
    return tuple(rows)


REFERENCE_OUTPUTS: Final = (
    "launcher_dry_run",
    "resolved_config",
    "tokenizer_and_template",
    "example_trace",
    "trainable_rows",
    "learning_rates",
    "token_masks",
    "shifted_ce",
    "structured_losses",
    "representative_predictions",
    "gradients",
    "first_update",
)
OFFLINE_REFERENCE_OUTPUTS: Final = (
    "launcher_dry_run",
    "resolved_config",
    "tokenizer_and_template",
    "trainable_rows",
    "learning_rates",
)


@dataclass(frozen=True)
class ReferenceRunInputs:
    """Inputs of one OLMo reference run.

    The same inputs, seeded weights and data draws are used at every milestone.
    ``admission`` is the executable admission of ``resolution``: its CLI binds
    the checkpoint the probe loads. Without it nothing can be executed.
    """

    resolution: OlmoPr21Resolution
    routes: tuple[str, ...] = PHASE0_OLMO_ROUTES
    admission: OlmoPr21Admission | None = None
    weight_seed: int = REFERENCE_SEED
    draw_seed: int = REFERENCE_SEED


class OlmoPr21ReferenceRunner:
    """Benchmark reference runner for the OLMo arm.

    It packages the Phase 0 six-route OLMo probe. Outputs that can be derived
    offline (launcher dry run, resolved config, tokenizer and template,
    trainable rows, configured learning rates) are real. Every other output
    needs the probe on the pinned checkpoint with real assets and raises
    ``NotImplementedError`` until that run exists; nothing is synthesized, and
    no tiny fixture, published score, LoRA run or causal diagnostic of another
    model can stand in for it.
    """

    probe: Final = PHASE0_PROBE
    outputs: Final = REFERENCE_OUTPUTS

    def __init__(self, inputs: ReferenceRunInputs) -> None:
        if tuple(inputs.routes) != PHASE0_OLMO_ROUTES:
            raise OlmoPr21PinError(f"the OLMo reference routes are {PHASE0_OLMO_ROUTES}")
        if inputs.admission is not None and inputs.admission.resolution != inputs.resolution:
            raise OlmoPr21PinError("the admission belongs to another resolution")
        self.inputs = inputs

    def executable_cli(self) -> tuple[str, ...]:
        """Return the admitted Hydra CLI, which binds every backbone load.

        Raises:
            OlmoPr21PinError: BLOCKED, the run was not admitted.
        """
        admission = self.inputs.admission
        if admission is None:
            raise OlmoPr21PinError(
                "BLOCKED: the reference run has no executable admission; admit_olmo_pr21_ar "
                "hashes the checkpoint snapshot and binds the backbone load to it"
            )
        return admission.executable_cli

    def output_status(self) -> dict[str, str]:
        """Return ``offline`` or the BLOCKED reason for every reference output."""
        return {
            name: "offline" if name in OFFLINE_REFERENCE_OUTPUTS else _blocked_message(name)
            for name in REFERENCE_OUTPUTS
        }

    def launcher_dry_run(self) -> LauncherDryRun:
        """Run the launcher dry run and check it matches the resolution."""
        resolution = self.inputs.resolution
        if resolution.catalog != CATALOG_PATH:
            raise OlmoPr21PinError("the launcher dry run reads only the reviewed catalog")
        run = launcher_dry_run(
            preset=resolution.preset,
            seed=resolution.seed,
            regime=resolution.regime,
            scale=resolution.scale,
        )
        if run.variant != resolution.variant or run.cli != resolution.launcher_cli:
            raise OlmoPr21PinError("the launcher dry run differs from the resolved overrides")
        return run

    def resolved_config(self) -> dict[str, Any]:
        """Return the composed Hydra config (interpolations unresolved).

        It is exact and holds site paths; publish ``public_record`` instead.
        """
        config = json.loads(self.inputs.resolution.composed_config_json)
        assert isinstance(config, dict)
        return config

    def tokenizer_and_template(self) -> dict[str, Any]:
        """Return the tokenizer record and the ChatML template's source digest."""
        return {
            "tokenizer": _plain(self.inputs.resolution.tokenizer),
            "template": {
                "path": CHAT_TEMPLATE_PATH,
                "sha256": _sha256_file(REPO_ROOT / CHAT_TEMPLATE_PATH),
            },
        }

    def trainable_rows(self) -> dict[str, int]:
        """Return the row-masked trainable embedding rows, token to row ID."""
        resolution = self.inputs.resolution
        return dict(zip(resolution.trainable_tokens, resolution.trainable_token_ids, strict=True))

    def learning_rates(self) -> dict[str, Any]:
        """Return the configured learning rates and the optimizer group rules."""
        training = self.inputs.resolution.training
        connector = training["lr_connector"]
        decay = training["weight_decay"]
        return {
            "learning_rate": training["learning_rate"],
            "lr_connector": connector,
            "weight_decay": decay,
            "groups": {
                "connector": {"lr": connector, "weight_decay": decay},
                "decoders": {"lr": connector, "weight_decay": decay},
                "new_token_embeddings": {"lr": connector, "weight_decay": 0.0},
            },
            "source": "configured; the optimizer's groups are recorded by the reference run",
        }

    def example_trace(self) -> NoReturn:
        """Example trace of each route. BLOCKED until the Phase 0 probe runs."""
        raise NotImplementedError(_blocked_message("example_trace"))

    def token_masks(self) -> NoReturn:
        """Text and modality token masks. BLOCKED until the Phase 0 probe runs."""
        raise NotImplementedError(_blocked_message("token_masks"))

    def shifted_ce(self) -> NoReturn:
        """Shifted cross-entropy per route. BLOCKED until the Phase 0 probe runs."""
        raise NotImplementedError(_blocked_message("shifted_ce"))

    def structured_losses(self) -> NoReturn:
        """Structured decoder losses. BLOCKED until the Phase 0 probe runs."""
        raise NotImplementedError(_blocked_message("structured_losses"))

    def representative_predictions(self) -> NoReturn:
        """Greedy predictions per route. BLOCKED until the Phase 0 probe runs."""
        raise NotImplementedError(_blocked_message("representative_predictions"))

    def gradients(self) -> NoReturn:
        """Gradients of the trainable groups. BLOCKED until the Phase 0 probe runs."""
        raise NotImplementedError(_blocked_message("gradients"))

    def first_update(self) -> NoReturn:
        """The first optimizer update. BLOCKED until the Phase 0 probe runs."""
        raise NotImplementedError(_blocked_message("first_update"))


def _blocked_message(output: str) -> str:
    return (
        f"BLOCKED: the OLMo reference output {output!r} needs {PHASE0_PROBE}; the Aurora "
        "reference job has not run. Never synthesize this output."
    )


def _check_request(pin: OlmoArmPin, *, preset: str, seed: int, regime: str) -> None:
    if regime == "lora":
        raise OlmoPr21PinError(
            "regime 'lora' is a LoRA run; it cannot fill the OLMo reference cells, which use "
            f"{pin.variant} ({pin.regime})"
        )
    if regime == "smoke":
        raise OlmoPr21PinError(
            "regime 'smoke' is an engineering check with a different variant; the OLMo "
            f"reference arm is {pin.variant} ({pin.regime})"
        )
    if regime != pin.regime:
        raise OlmoPr21PinError(f"unsupported regime {regime!r}; the OLMo arm is {pin.regime!r}")
    if preset not in PR21_PRESETS:
        raise OlmoPr21PinError(
            f"preset {preset!r} is not a PR #21 benchmark preset; expected one of {PR21_PRESETS}"
        )
    if type(seed) is not int or seed not in PR21_SEEDS:
        raise OlmoPr21PinError(
            f"seed {seed!r} is not a PR #21 benchmark seed; use 42 for reference replication "
            "and 43 or 44 for matched repeats"
        )


def _check_extra_overrides(extra_overrides: Sequence[str]) -> tuple[str, ...]:
    if isinstance(extra_overrides, str):
        raise OlmoPr21PinError("extra_overrides must be a sequence of strings, not one string")
    extras = tuple(extra_overrides)
    if not extras:
        return ()
    if not all(isinstance(item, str) for item in extras):
        raise OlmoPr21PinError("extra_overrides must be strings")
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from hydra.core.override_parser.types import OverrideType

    try:
        parsed = OverridesParser.create().parse_overrides(list(extras))
    except Exception as exc:
        raise OlmoPr21PinError(f"could not parse extra overrides: {exc}") from exc
    for text, override in zip(extras, parsed, strict=True):
        key = override.key_or_group
        if key == "model.backend":
            value = override.value()
            if (
                isinstance(value, str)
                and value in _known_backends()
                and is_diffusion_backend(value)
            ):
                raise OlmoPr21PinError(
                    f"{text!r} selects a diffusion model; {OLMO_PR21_ARM.variant} is the 1B OLMo "
                    "autoregressive launch and never carries a diffusion model. Use the "
                    f"{PR21_THREE_ARM!r} harness for the diffusion arms"
                )
            raise OlmoPr21PinError(f"{text!r}: the selector already pins model.backend=hf_ar")
        allowed = (
            key.split(".", 1)[0] in _EXTRA_OVERRIDE_ROOTS
            and "." in key
            and override.type == OverrideType.CHANGE
            and override.package is None
            and not override.is_sweep_override()
        )
        if not allowed:
            raise OlmoPr21PinError(
                f"extra override {text!r} would change the pinned arm; only plain wandb.* and "
                "hydra.* settings are allowed, and any other change is a separate corrected run"
            )
    return extras


def _refuse_working_directory_change(extra_overrides: Sequence[str], pin: OlmoArmPin) -> None:
    """Refuse an extra override that could move an admitted run out of the root.

    Only a plain ``hydra.job.chdir=false`` passes, in any letter case. A true
    value, an interpolation (an environment variable can make it true at
    launch), any other spelling and ``hydra.job`` set as a whole are refused.

    Then every other override of a Hydra setting must be plain run plumbing:
    a ``_HYDRA_PLUMBING`` key, changed with no prefix or package, set to a
    plain value with no interpolation. Hydra's own hooks (callbacks, launcher,
    sweeper, logging, job environment, search path, mode) act when Hydra
    starts, before ``train.main`` runs, and a lazy callback can change the
    working directory there, so each is refused in any spelling.
    """
    extras = _check_extra_overrides(extra_overrides)
    if not extras:
        return
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from hydra.core.override_parser.types import OverrideType

    parsed = OverridesParser.create().parse_overrides(list(extras))
    for text, override in zip(extras, parsed, strict=True):
        key = override.key_or_group
        plain_false = (
            override.value() is False and override.get_value_string().strip().lower() == "false"
        )
        if key == "hydra.job" or (key == _CHDIR_KEY and not plain_false):
            raise OlmoPr21PinError(_working_directory_refusal(f"extra override {text!r}", pin))
    for text, override in zip(extras, parsed, strict=True):
        key = override.key_or_group
        # A package can move any group into the hydra node, so it counts too.
        if override.package is None and re.split(r"[./]", key, maxsplit=1)[0] != "hydra":
            continue
        plumbing = (
            key in _HYDRA_PLUMBING
            and override.type == OverrideType.CHANGE
            and override.package is None
            and not override.is_sweep_override()
            # A chdir override got here only as a plain false.
            and (key == _CHDIR_KEY or _is_plain_text(override))
        )
        if not plumbing:
            raise OlmoPr21PinError(_hydra_hook_refusal(f"extra override {text!r}", pin))


def _is_plain_text(override: Any) -> bool:
    """Whether a parsed override's value is a plain string, as written.

    No interpolation, and no grammar function such as ``str(...)``: the text
    is the value itself, bare or in one pair of quotes.
    """
    value = override.value()
    if not isinstance(value, str) or "${" in value:
        return False
    return override.get_value_string().strip() in (value, f"'{value}'", f'"{value}"')


def _hydra_hook_refusal(what: str, pin: OlmoArmPin) -> str:
    return (
        f"{what} would let Hydra act before train.main runs: its own settings (callbacks, "
        "launcher, sweeper, logging, job environment, search path, mode) can run code, set the "
        "environment or change the working directory. The verified tokenizer "
        f"{pin.tokenizer.path!r} is a path relative to the repository root, so an admission "
        "keeps Hydra's own hooks out of the run: an extra override under hydra may only set "
        f"hydra.run.dir to a plain value with no interpolation, or {_CHDIR_KEY} to a plain false"
    )


def _working_directory_refusal(what: str, pin: OlmoArmPin) -> str:
    return (
        f"{what} could make Hydra change the working directory before train.main runs; the "
        f"verified tokenizer {pin.tokenizer.path!r} is a path relative to the repository root, "
        "so the run could load a tokenizer this admission never checked. An admitted run "
        f"leaves {_CHDIR_KEY} unset or sets it to false"
    )


def _known_backends() -> frozenset[str]:
    from src.backends import list_backends

    return frozenset(list_backends())


def _load_launcher() -> Any:
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.append(root)
    try:
        launcher = importlib.import_module(LAUNCHER_MODULE)
    except ImportError as exc:
        raise OlmoPr21PinError(
            f"cannot import the reviewed launcher {LAUNCHER_PATH}: {exc}"
        ) from exc
    location = getattr(launcher, "__file__", None)
    if location is None or Path(location).resolve() != (REPO_ROOT / LAUNCHER_PATH).resolve():
        raise OlmoPr21PinError(f"{LAUNCHER_MODULE} is not this checkout's {LAUNCHER_PATH}")
    return launcher


def _check_launcher_overrides(merged: Mapping[str, Any], pin: OlmoArmPin) -> None:
    for key in (
        "model.backend",
        "model.backend_options",
        "model.backend_contract_version",
        BINDING_KEY,
    ):
        if key not in merged:
            continue
        value = merged[key]
        if (
            key == "model.backend"
            and isinstance(value, str)
            and value in _known_backends()
            and is_diffusion_backend(value)
        ):
            raise OlmoPr21PinError(
                f"catalog variant {pin.variant} sets model.backend={value!r}, a diffusion model; "
                "a diffusion model must never be labeled as the 1B OLMo launch"
            )
        raise OlmoPr21PinError(
            f"catalog variant {pin.variant} sets {key}; the reviewed PR #21 catalog does not"
        )


def _compose(overrides: Sequence[str]) -> tuple[dict[str, Any], dict[str, str]]:
    config, choices, _ = _compose_with_hydra(overrides)
    return config, choices


def _compose_with_hydra(
    overrides: Sequence[str],
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Compose the run config; return it, its choices and Hydra's own node."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    if GlobalHydra.instance().is_initialized():
        raise OlmoPr21PinError(
            "Hydra is already initialized in this process; resolve the selector before "
            "starting a Hydra app and pass its hydra_cli to that app"
        )
    try:
        with initialize_config_dir(version_base="1.2", config_dir=str(REPO_ROOT / CONF_DIR)):
            cfg = compose(config_name="config", overrides=list(overrides), return_hydra_config=True)
    except Exception as exc:
        raise OlmoPr21PinError(f"Hydra composition failed: {exc}") from exc
    container = OmegaConf.to_container(cfg, resolve=False)
    if not isinstance(container, dict):
        raise OlmoPr21PinError("Hydra composition did not produce a mapping")
    config: dict[str, Any] = {}
    for key, value in container.items():
        if not isinstance(key, str):
            raise OlmoPr21PinError(f"Hydra composition produced a non-string key {key!r}")
        config[key] = value
    hydra_node = config.pop("hydra")
    raw_choices = hydra_node["runtime"]["choices"]
    choices = {
        str(group): str(choice)
        for group, choice in raw_choices.items()
        if not str(group).startswith("hydra/")
    }
    return config, choices, hydra_node


_MISSING: Final = object()


def _lookup(container: Mapping[str, Any], dotted: str) -> Any:
    node: Any = container
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


def _same(actual: Any, expected: Any) -> bool:
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_same(a, e) for a, e in zip(actual, expected, strict=True))
        )
    if isinstance(expected, Mapping):
        return (
            isinstance(actual, Mapping)
            and set(actual) == set(expected)
            and all(_same(actual[key], value) for key, value in expected.items())
        )
    return type(actual) is type(expected) and actual == expected


def _check_composed(
    config: Mapping[str, Any],
    choices: Mapping[str, str],
    pin: OlmoArmPin,
    *,
    preset: str,
    seed: int,
) -> None:
    backend = _lookup(config, "model.backend")
    if isinstance(backend, str) and backend in _known_backends() and is_diffusion_backend(backend):
        raise OlmoPr21PinError(
            f"the composed config selects diffusion backend {backend!r}; {pin.variant} is the 1B "
            "OLMo autoregressive launch and never carries a diffusion model"
        )
    if choices.get("model") != pin.model_preset:
        raise OlmoPr21PinError(
            f"the catalog selects model preset {choices.get('model')!r}; the OLMo arm is "
            f"{pin.model_preset!r}"
        )
    if choices.get("exp") != pin.exp_config:
        raise OlmoPr21PinError(f"the exp group is {choices.get('exp')!r}, not {pin.exp_config!r}")

    ids = pin.tokenizer.token_ids
    width = pin.embedding_width
    expected: dict[str, Any] = {
        "model.backend": None,
        "model.backend_contract_version": 1,
        "model.backbone_id": pin.checkpoint.model_id,
        "model.backbone_revision": pin.checkpoint.revision,
        "model.tokenizer_id": pin.tokenizer.path,
        "model.freeze_backbone": True,
        "model.freeze_encoders": True,
        "model.trainable_token_ids": list(pin.trainable_tokens),
        "model.modalities": list(pin.modalities),
        "model.output_decoders": list(pin.output_decoders),
        "model.is_interleaved_qa": True,
        "model.d_text": width,
        "model.decoder_configs.time_series.bridge.output_dim": width,
        "model.modality_start_end_token_indices.time_series": [ids["<ts>"], ids["<ts/>"]],
        "model.modality_start_end_token_indices.crystal": [
            ids["<crystal_start>"],
            ids["<crystal_end>"],
        ],
        "model.modality_start_end_token_indices.dna_reference": [
            "<dna_ref_start>",
            "<dna_ref_end>",
        ],
        "model.modality_start_end_token_indices.dna_variant": [
            "<dna_var_start>",
            "<dna_var_end>",
        ],
        "model.decoder_configs.crystal.atom_token_ids": [
            ids[f"[atoms_{index}]"] for index in range(8)
        ],
        **{f"training.{key}": value for key, value in pin.training.items()},
        "data.mixture_config": MIXTURE_PATH,
        "data.mixture_preset": preset,
        "system.seed": seed,
        "exp.id": pin.selector,
        "exp.variant": pin.variant,
    }
    mismatches = []
    for path, value in expected.items():
        actual = _lookup(config, path)
        if not _same(actual, value):
            shown = "<missing>" if actual is _MISSING else repr(actual)
            mismatches.append(f"{path} is {shown}, expected {value!r}")
    if _lookup(config, "model.backend_options") not in (_MISSING, None):
        mismatches.append("model.backend_options is set; the OLMo arm has none")
    if _lookup(config, BINDING_KEY) is not _MISSING:
        mismatches.append(f"{BINDING_KEY} is set; only admit_olmo_pr21_ar binds the backbone")
    if mismatches:
        raise OlmoPr21PinError(
            "the composed config does not match the pinned OLMo arm: " + "; ".join(mismatches)
        )


def _check_arm(arm: BenchmarkArm) -> None:
    descriptor = describe_backend(arm.backend)
    missing = set(arm.required_capabilities) - descriptor.capabilities
    if missing:
        raise OlmoPr21PinError(
            f"arm {arm.name!r}: backend {arm.backend!r} lacks capabilities {sorted(missing)}"
        )
    diffusion = is_diffusion_backend(arm.backend)
    if arm.role == "reference":
        if diffusion or arm.backend != OLMO_PR21_ARM.backend:
            raise OlmoPr21PinError(f"the reference arm {arm.name!r} must be the hf_ar OLMo arm")
        return
    if not diffusion:
        raise OlmoPr21PinError(f"contrast arm {arm.name!r} is not a diffusion backend")
    if arm.launch_scale is not None or arm.catalog_variant is not None:
        raise OlmoPr21PinError(
            f"diffusion arm {arm.name!r} carries launch label "
            f"{arm.launch_scale!r}/{arm.catalog_variant!r}; a diffusion model is never a 1B launch"
        )


def _mixture_tasks(preset: str) -> tuple[tuple[str, ...], dict[str, str], dict[str, float]]:
    # CI's mypy has the PyYAML stubs and a local env may not: the ignore is needed
    # without them and unused (warn_unused_ignores) with them.
    import yaml  # type: ignore[import-untyped,unused-ignore]

    from src.data.hierarchical_mixture import resolve_hierarchical_preset

    if preset not in PR21_PRESETS:
        raise OlmoPr21PinError(f"preset {preset!r} is not a PR #21 benchmark preset")
    mixture = yaml.safe_load((REPO_ROOT / MIXTURE_PATH).read_text(encoding="utf-8"))
    sources = mixture["sources"]
    scientific = {
        name: str(source["objective"])
        for name, source in sources.items()
        if source.get("modality") != "text"
    }
    if set(scientific) != set(PR21_TASKS) or TEXT_REPLAY_ROUTE in scientific:
        raise OlmoPr21PinError(
            f"the mixture's scientific sources are {sorted(scientific)}; the benchmark tasks are "
            f"{sorted(PR21_TASKS)}"
        )
    weights = resolve_hierarchical_preset(mixture, preset)
    objectives = {task: scientific[task] for task in PR21_TASKS}
    return PR21_TASKS, objectives, {name: float(value) for name, value in weights.items()}


def _checkpoint_config(path: Path, pin: CheckpointPin) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise OlmoPr21PinError("checkpoint config.json is not a JSON object")
    if config.get("model_type") != pin.model_type:
        raise OlmoPr21PinError(
            f"checkpoint model_type is {config.get('model_type')!r}; the pin is {pin.model_type!r}"
        )
    hidden = config.get("hidden_size")
    if type(hidden) is not int or hidden != pin.hidden_size:
        raise OlmoPr21PinError(
            f"checkpoint hidden_size is {hidden!r}; the OLMo arm needs {pin.hidden_size}-wide "
            "embeddings"
        )
    tied = config.get("tie_word_embeddings", False)
    if not isinstance(tied, bool):
        raise OlmoPr21PinError("checkpoint tie_word_embeddings is not a boolean")
    keys = (
        "architectures",
        "vocab_size",
        "num_hidden_layers",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "torch_dtype",
    )
    observed = {key: config.get(key) for key in keys}
    return {
        "model_type": pin.model_type,
        "hidden_size": hidden,
        "tie_word_embeddings": tied,
        **observed,
    }


def _embedding_shapes(
    snapshot: Path, pin: CheckpointPin, *, tied: bool
) -> dict[str, dict[str, Any]]:
    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict):
        raise OlmoPr21PinError("checkpoint index has no weight_map")
    names = ["model.embed_tokens.weight"] + ([] if tied else ["lm_head.weight"])
    shapes: dict[str, dict[str, Any]] = {}
    headers: dict[str, dict[str, Any]] = {}
    for name in names:
        shard = weight_map.get(name)
        if not isinstance(shard, str) or shard not in pin.files:
            raise OlmoPr21PinError(f"checkpoint index maps {name} to {shard!r}, not a pinned shard")
        if shard not in headers:
            headers[shard] = _safetensors_header(snapshot / shard)
        entry = headers[shard].get(name)
        if not isinstance(entry, dict):
            raise OlmoPr21PinError(f"shard {shard} has no tensor {name}")
        shape = entry.get("shape")
        dtype = entry.get("dtype")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or not all(type(dim) is int and dim > 0 for dim in shape)
        ):
            raise OlmoPr21PinError(f"{name} has shape {shape!r}; expected a 2-D table")
        if shape[1] != pin.hidden_size:
            raise OlmoPr21PinError(
                f"{name} is {shape[1]} wide; the OLMo arm needs {pin.hidden_size}-wide embeddings"
            )
        itemsize = _SAFETENSORS_ITEMSIZE.get(str(dtype))
        if (
            itemsize is None
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or offsets[1] - offsets[0] != shape[0] * shape[1] * itemsize
        ):
            raise OlmoPr21PinError(f"{name} has inconsistent dtype or data offsets in {shard}")
        shapes[name] = {"shard": shard, "dtype": dtype, "shape": list(shape)}
    return shapes


def _safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise OlmoPr21PinError(f"{path.name} is too short to be a safetensors file")
        (length,) = struct.unpack("<Q", prefix)
        if length <= 0 or length > _MAX_SAFETENSORS_HEADER:
            raise OlmoPr21PinError(f"{path.name} has an implausible header length {length}")
        raw = handle.read(length)
    if len(raw) != length:
        raise OlmoPr21PinError(f"{path.name} has a truncated header")
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise OlmoPr21PinError(f"{path.name} header is not a JSON object")
    return header


def _tokenizer_vocab(data: Any) -> dict[str, int]:
    model = data.get("model") if isinstance(data, dict) else None
    base = model.get("vocab") if isinstance(model, dict) else None
    if not isinstance(base, dict):
        raise OlmoPr21PinError("tokenizer.json has no model vocabulary")
    vocab = {str(token): int(tid) for token, tid in base.items()}
    for added in data.get("added_tokens", []):
        token, tid = added.get("content"), added.get("id")
        if not isinstance(token, str) or type(tid) is not int:
            raise OlmoPr21PinError("tokenizer.json has a malformed added token")
        if vocab.get(token, tid) != tid:
            raise OlmoPr21PinError(f"added token {token!r} conflicts with the model vocabulary")
        vocab[token] = tid
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise OlmoPr21PinError("tokenizer vocabulary IDs are not unique and contiguous")
    return vocab


def _vocab_fingerprint(vocab: Mapping[str, int]) -> str:
    encoded = json.dumps(dict(vocab), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_digests(catalog: Path, choices: Mapping[str, str]) -> dict[str, str]:
    paths = [
        REPO_ROOT / LAUNCHER_PATH,
        REPO_ROOT / "tools/_launch_common.py",
        catalog,
        REPO_ROOT / CONF_DIR / "config.yaml",
        REPO_ROOT / CONF_DIR / "model" / f"{choices['model']}.yaml",
        REPO_ROOT / CONF_DIR / "training" / f"{choices['training']}.yaml",
        REPO_ROOT / CONF_DIR / "exp" / f"{choices['exp']}.yaml",
        REPO_ROOT / MIXTURE_PATH,
        REPO_ROOT / CHAT_TEMPLATE_PATH,
        REPO_ROOT / "src/data/hierarchical_mixture.py",
        REPO_ROOT / "src/training/freeze_policy.py",
        REPO_ROOT / "src/training/trainer_zone_a.py",
        REPO_ROOT / "src/decoders/lm_head.py",
        REPO_ROOT / "src/model.py",
    ]
    return {_display(path): _sha256_file(path) for path in paths}


def _display(path: str | os.PathLike[str]) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return f"<external>/{resolved.name}"


def _row_masked_tables(model: Any) -> dict[int, int]:
    token_ids = tuple(getattr(model, "_trainable_token_id_list", ()) or ())
    backbone = getattr(model, "backbone", None)
    if not token_ids or backbone is None:
        return {}
    tables: dict[int, int] = {}
    input_weight = getattr(_call(backbone, "get_input_embeddings"), "weight", None)
    if input_weight is None:
        return {}
    rows = len(token_ids)
    tables[id(input_weight)] = rows * int(input_weight.shape[1])
    output_weight = getattr(_call(backbone, "get_output_embeddings"), "weight", None)
    if (
        output_weight is not None
        and output_weight is not input_weight
        and output_weight.shape[0] == input_weight.shape[0]
    ):
        tables[id(output_weight)] = rows * int(output_weight.shape[1])
    return tables


def _call(obj: Any, method: str) -> Any:
    function = getattr(obj, method, None)
    return function() if callable(function) else None


def _report_modules(model: Any) -> list[tuple[str, Any]]:
    modules: list[tuple[str, Any]] = []
    for name, child in model.named_children():
        if name in _GROUPED_CHILDREN:
            entries = list(child.named_children())
            modules.extend((f"{name}.{key}", sub) for key, sub in entries)
            modules.append((name, child))
        else:
            modules.append((name, child))
    return modules


def _plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _config_json(config: Mapping[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)


def _is_loader_file(name: str) -> bool:
    return name.endswith(_LOADER_SUFFIXES) or name.startswith("adapter_")


def check_publishable(record: Any, *, private_roots: Iterable[str] = ()) -> None:
    """Reject a record meant for publication that still holds a private path.

    Every key and string is checked, and a string that holds JSON is parsed and
    checked too. So is each level of the JSON escapes in a string, wherever
    they are (``_json_views``): in a bare JSON string, an override or prose an
    escaped slash ('\\/', '\\u002f') is judged as the path it spells, and a
    string whose escapes do not resolve within ``_MAX_JSON_LEVELS`` levels is
    rejected. An absolute or home-relative path is rejected, with any number
    of leading slashes and whatever URI scheme precedes it (``file:``, ``s3:``),
    and it runs to the end of its token, brackets included. Only the scheme,
    authority and path of an ``http`` or ``https`` URL whose authority is a
    plain host name, an IPv4 address or a bracketed IPv6 address, with
    optional user info and port, are public; any other authority makes the
    token a path from its ``//`` on. In a public URL's path another path
    starts only after ``=`` or ``:``; its query and fragment are checked like
    any other text, where ``?``, ``#`` and ``&`` start one too. The check fails
    closed: a doubled slash anywhere outside a public URL's scheme, authority
    and path is rejected even where no path starts, and so is any occurrence
    of a private root: this checkout, the home directory and
    ``private_roots``. The error names where the path is, never the path.

    Raises:
        OlmoPr21PublicationError: a private path is present.
    """
    roots = {str(REPO_ROOT), str(Path.home()), *private_roots}
    problems: list[str] = []
    _check_public(record, "$", tuple(root for root in roots if len(root) > 1), problems)
    if problems:
        shown = ", ".join(problems[:10]) + (
            f" and {len(problems) - 10} more" if len(problems) > 10 else ""
        )
        raise OlmoPr21PublicationError(f"the record still holds a private path at {shown}")


def _check_public(value: Any, where: str, roots: tuple[str, ...], problems: list[str]) -> None:
    if isinstance(value, Mapping):
        for index, (key, item) in enumerate(value.items()):
            name = str(key)
            if _is_private(name, roots):
                problems.append(f"{where}.<key {index}>")
                name = f"<key {index}>"
            _check_public(item, f"{where}.{name}", roots, problems)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_public(item, f"{where}[{index}]", roots, problems)
    elif isinstance(value, str):
        if _is_private(value, roots):
            problems.append(where)
        nested = _nested_json(value)
        if nested is not _MISSING:
            _check_public(nested, f"{where}<json>", roots, problems)


def _is_private(text: str, roots: tuple[str, ...]) -> bool:
    """Whether ``text`` holds a private path as it is or at any level of JSON escapes.

    Each level ``_json_views`` decodes is checked like the text itself, so an
    escaped spelling ('\\/', '\\u002f') is judged as the path it spells. Text
    whose escapes do not resolve within ``_MAX_JSON_LEVELS`` is private.
    """
    views, resolved = _json_views(text)
    return not resolved or any(
        next(_site_paths(view), None) is not None
        or "//" in _outside_public_urls(view)
        or any(root in view for root in roots)
        for view in (text, *(view for view, _ in views))
    )


def _is_pure_escape(escape: re.Match[str]) -> bool:
    """Whether a ``_HOST_ESCAPE`` match is a JSON escape with no literal backslash.

    One level of JSON doubles every backslash, so an escape at level d has
    2**(d-1) backslashes before its 'u': 1, 2, 4, 8. Any other run is
    (2k+1)*2**(d-1) backslashes for some k of at least one (3, 6, 12 for one
    backslash, 5, 10 for two): at level d it is k escaped backslashes and
    then the escape, so the host holds a literal backslash, which is no host
    name character.
    """
    run = len(escape.group(1))
    return run & (run - 1) == 0


def _escaped_characters(name: str) -> Iterator[int]:
    """Yield the code point of each JSON escape in a host name, left to right.

    An escape whose run of backslashes is not a power of two
    (``_is_pure_escape``) yields the literal backslash it holds, U+005C, and
    is never half of a pair. A high surrogate escape followed at once by a
    low surrogate escape with the same run of backslashes, a power of two, is
    one code point, as ``json.loads`` reads the pair at that level of JSON.
    Any other escape is one code point on its own, a lone or reversed
    surrogate included.
    """
    escapes = list(_HOST_ESCAPE.finditer(name))
    index = 0
    while index < len(escapes):
        escape = escapes[index]
        index += 1
        if not _is_pure_escape(escape):
            yield ord("\\")
            continue
        code = int(escape.group(2), 16)
        if 0xD800 <= code < 0xDC00 and index < len(escapes):
            low = escapes[index]
            low_code = int(low.group(2), 16)
            if (
                low.start() == escape.end()
                and low.group(1) == escape.group(1)
                and 0xDC00 <= low_code < 0xE000
            ):
                code = 0x10000 + (code - 0xD800) * 0x400 + (low_code - 0xDC00)
                index += 1
        yield code


def _is_public_host(url: re.Match[str]) -> bool:
    """Whether a ``_PUBLIC_URL`` match's host is public.

    A bracketed host must be an IPv6 address, and each character a host name
    holds as JSON escapes (a non-ASCII one, as JSON text holds it) must be a
    letter or digit (``str.isalnum``), as each raw non-ASCII character in it
    is. A surrogate pair is read as the one character it encodes; a lone
    surrogate, an escaped separator or any other escaped character that is
    no letter or digit makes the host not public. So does an escape whose
    run of backslashes is not a power of two: one level of JSON doubles each
    backslash, so any other run holds a literal backslash at some level
    (``_is_pure_escape``). This keeps the raw, serialized and decoded forms
    of one value on the same verdict. The escapes are decoded for this
    verdict only; where the URL ends does not change. The redactor and the
    publication gate both decide with this function.
    """
    name = url.group("name")
    if name is not None:
        return all(chr(code).isalnum() for code in _escaped_characters(name))
    ipv6 = url.group("ipv6")
    if ipv6 is None:
        return True
    try:
        ipaddress.IPv6Address(ipv6)
    except ValueError:
        return False
    return True


def _location_end(text: str, start: int) -> int | None:
    """Return where the location that starts at ``start`` ends, or None.

    A location runs to the end of its token (``_TOKEN_END``) whatever it holds,
    brackets included, so no part of the token after its start goes unexamined.
    Only the closing brackets at its very end that it did not open are given
    back, so the brackets around it stay: '[/a,/b]' and 'f(/x)' keep theirs.
    None if nothing is left after its leading '~' and slashes ('x=/', 'f(/)').
    """
    token = _TOKEN_END.search(text, start)
    end = len(text) if token is None else token.start()
    opened = dict.fromkeys(_OPENS.values(), 0)
    unopened: set[int] = set()
    for index in range(start, end):
        char = text[index]
        if char in opened:
            opened[char] += 1
        elif char in _OPENS:
            if opened[_OPENS[char]]:
                opened[_OPENS[char]] -= 1
            else:
                unopened.add(index)
    while end - 1 in unopened:
        end -= 1
    lead = _LOCATION_LEAD.match(text, start)
    return end if lead is not None and end > lead.end() else None


def _url_location(url: re.Match[str]) -> tuple[int, int] | None:
    """Return the span of the location a non-public URL match is, from its ``//`` on."""
    start = url.start() + url.group(0).index("//")
    end = _location_end(url.string, start)
    return None if end is None else (start, end)


def _path_location(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Return the span of the first location in a public URL's path, or None.

    ``text[start:end]`` is the path. A location starts in it only after '='
    or ':' (``_PATH_LOCATION``) and, like any other, runs to the end of its
    token, past the end of the path. A public URL in the path is part of it,
    and its own path is searched in turn; one whose host ``_is_public_host``
    rejects is a location from its ``//`` on.
    """
    pos = start
    while (match := _SCAN_PATH.search(text, pos, end)) is not None:
        if match.group("url") is None:
            location_end = _location_end(text, match.start())
            if location_end is not None:
                return match.start(), location_end
            pos = match.end()
        elif _is_public_host(match):
            pos = match.end() if match.group("path") is None else match.start("path")
        else:
            return _url_location(match)
    return None


def _scan(text: str) -> Iterator[tuple[re.Match[str] | None, tuple[int, int]]]:
    """Yield each public URL and each location in ``text``, left to right.

    A public URL comes with its match and the span of its scheme, authority and
    path, cut short where a location starts in its path (``_path_location``);
    a location comes with ``None`` and runs to the end of its token
    (``_location_end``). The spans do not overlap. A URL whose host
    ``_is_public_host`` rejects is not public: from its ``//`` on its token is
    a location. Scanning goes on after each span, so a URL's query and
    fragment are scanned like free text.
    """
    pos = 0
    while (match := _SCAN.search(text, pos)) is not None:
        if match.group("url") is not None and _is_public_host(match):
            found = None
            if match.group("path") is not None:
                found = _path_location(text, *match.span("path"))
            yield match, (match.start(), match.end() if found is None else found[0])
            if found is not None:
                yield None, found
            pos = match.end() if found is None else found[1]
            continue
        if match.group("url") is not None:
            found = _url_location(match)
        else:
            location_end = _location_end(text, match.start())
            found = None if location_end is None else (match.start(), location_end)
        if found is not None:
            yield None, found
        pos = match.end() if found is None else found[1]


def _site_paths(text: str) -> Iterator[tuple[int, int]]:
    """Yield the spans of the site paths in ``text``, left to right.

    A site path is any location outside a public URL's scheme, authority and
    path, to the end of its token. A URL's query and fragment are not public,
    so a path that starts in them (``?/x``, ``#//x``, ``?a=1&~/x``) is found
    like any other. In its path a location starts only after '=' or ':'
    (``/a=/x``); '&', '~' and a doubled slash are part of the public path
    there (``/a&/b``, ``/~user/x``, ``/a//b``).
    """
    for url, span in _scan(text):
        if url is None:
            yield span


def _outside_public_urls(text: str) -> str:
    """Return ``text`` with every public URL's scheme, authority and path cut out."""
    kept: list[str] = []
    last = 0
    for url, (start, end) in _scan(text):
        if url is not None:
            kept.append(text[last:start])
            last = end
    kept.append(text[last:])
    return " ".join(kept)


def _is_site_location(text: str) -> bool:
    """Whether ``text`` is one site path as a whole, a URI scheme before it allowed."""
    scheme = _SCHEME.match(text)
    start = scheme.end() if scheme else 0
    # Searched from the start, so an http or https URL is seen as one.
    return list(_site_paths(text)) == [(start, len(text))]


def _nested_json(text: str) -> Any:
    if not text.lstrip().startswith(("{", "[")):
        return _MISSING
    try:
        return json.loads(text)
    except ValueError:
        return _MISSING


def _json_unescape(text: str) -> tuple[str, list[int]] | None:
    """Decode one level of JSON string escapes wherever they are in ``text``.

    Return the decoded text and, for each of its indices and its end, the
    index in ``text`` where that character's spelling starts; None if
    ``text`` holds no escape (``_JSON_ESCAPE``). Escapes are read left to
    right as ``json.loads`` reads a string, so '\\\\/' is a backslash and then
    '/', and a high surrogate escape right before a low one is one character.
    Where a JSON payload starts does not matter: a bare string, an object, a
    ``key='...'`` override, a CLI entry and prose are decoded alike.
    """
    escapes = list(_JSON_ESCAPE.finditer(text))
    if not escapes:
        return None
    chars: list[str] = []
    origin: list[int] = []
    last = 0
    index = 0
    while index < len(escapes):
        escape = escapes[index]
        index += 1
        chars.append(text[last : escape.start()])
        origin.extend(range(last, escape.start()))
        last = escape.end()
        if escape.group(1) is not None:
            chars.append(_JSON_SIMPLE_ESCAPES[escape.group(1)])
        else:
            code = int(escape.group(2), 16)
            low = escapes[index] if index < len(escapes) else None
            if (
                0xD800 <= code < 0xDC00
                and low is not None
                and low.start() == last
                and low.group(2) is not None
                and 0xDC00 <= int(low.group(2), 16) < 0xE000
            ):
                code = 0x10000 + (code - 0xD800) * 0x400 + (int(low.group(2), 16) - 0xDC00)
                last = low.end()
                index += 1
            chars.append(chr(code))
        origin.append(escape.start())
    chars.append(text[last:])
    origin.extend(range(last, len(text) + 1))
    return "".join(chars), origin


def _json_views(text: str) -> tuple[list[tuple[str, list[int]]], bool]:
    """Return each level of JSON escapes in ``text`` decoded, and whether they resolved.

    Level k is level k - 1 with its escapes decoded (``_json_unescape``),
    with a map from each of its indices to an index in ``text``, so a span
    found in it is a span of ``text``. The levels stop where no escape is
    left, at most ``_MAX_JSON_LEVELS`` of them; False if one is left there.
    The publication gate, the private roots and the redactor all read
    escaped spellings through this.
    """
    views: list[tuple[str, list[int]]] = []
    current = text
    for _ in range(_MAX_JSON_LEVELS):
        decoded = _json_unescape(current)
        if decoded is None:
            return views, True
        current, step = decoded
        if views:
            mapped = views[-1][1]
            step = [mapped[position] for position in step]
        views.append((current, step))
    return views, _JSON_ESCAPE.search(current) is None


def _private_roots(record: Any) -> set[str]:
    """Return every site path in ``record``, nested JSON and JSON escapes included.

    A site path that only a level of JSON escapes shows is a root both as it
    is decoded and as it is spelled in ``record``.
    """
    roots: set[str] = set()
    if isinstance(record, Mapping):
        for key, item in record.items():
            roots |= _private_roots(str(key)) | _private_roots(item)
    elif isinstance(record, (list, tuple)):
        for item in record:
            roots |= _private_roots(item)
    elif isinstance(record, str):
        roots.update(record[start:end] for start, end in _site_paths(record))
        for view, origin in _json_views(record)[0]:
            for start, end in _site_paths(view):
                roots.update((view[start:end], record[origin[start] : origin[end]]))
        nested = _nested_json(record)
        if nested is not _MISSING:
            roots |= _private_roots(nested)
    return roots


def _redact_text(text: str, named: Mapping[str, str]) -> str:
    """Replace the private paths in one string, leaving the rest as it is.

    ``named`` maps exact private values to their placeholders. A
    ``${oc.env:VAR,<default>}`` default that is a site path as a whole becomes
    ``<site-default>``, keeping the variable name, and any other site path
    becomes ``<private-path>``. A site path is an absolute or home-relative
    path with any number of leading slashes, to the end of its token; a URI
    scheme before it stays (``file:<private-path>``, ``s3:<private-path>``).
    The scheme, authority and path of an ``http`` or ``https`` URL with a
    public authority are public and kept; a site path in its query or
    fragment is not, and a URL with any other authority keeps only its scheme
    (``https:<private-path>``). The publication gate finds the same
    site paths, so whatever this leaves passes it unless a doubled slash
    outside a public URL is left. Then a site path that only a level of JSON
    escapes shows (``_json_views``, '\\/zq7' or '\\u002fzq7') has its spelling
    in the text replaced the same way (``_redact_escaped``).
    """
    for value, placeholder in named.items():
        text = text.replace(value, placeholder)
    text = _ENV_DEFAULT.sub(_env_default_placeholder, text)
    return _redact_escaped(_replace_spans(text, _site_paths(text)))


def _replace_spans(text: str, spans: Iterable[tuple[int, int]]) -> str:
    """Replace each of the ordered, disjoint ``spans`` of ``text`` with ``PRIVATE_PATH``."""
    kept: list[str] = []
    last = 0
    for start, end in spans:
        kept += [text[last:start], PRIVATE_PATH]
        last = end
    kept.append(text[last:])
    return "".join(kept)


def _redact_escaped(text: str) -> str:
    """Replace the spelling of each site path that a level of JSON escapes shows.

    The first level of ``_json_views`` that shows a site path has each one's
    span in ``text`` replaced with ``PRIVATE_PATH``, and the levels are read
    again, until none shows one. The placeholder holds no slash or backslash
    and no escape runs across its '<' and '>', so each round removes a
    spelled slash for good and this ends.
    The rest of the text is kept as it is: '"\\"\\\\/zq7\\""' becomes
    '"\\"<private-path>\\""', still JSON at each level. Text whose escapes do
    not resolve is left for the publication gate, which refuses it.
    """
    for _ in range(len(text) + 1):
        spans = next(
            (
                [(origin[start], origin[end]) for start, end in found]
                for view, origin in _json_views(text)[0]
                if (found := list(_site_paths(view)))
            ),
            None,
        )
        if spans is None:
            break
        text = _replace_spans(text, spans)
    return text


def _env_default_placeholder(match: re.Match[str]) -> str:
    if not _is_site_location(match.group(2).strip()):
        return match.group(0)
    return f"${{oc.env:{match.group(1)},{SITE_DEFAULT}}}"


def _redact_plain(value: Any, named: Mapping[str, str]) -> Any:
    """Redact every string of plain data, JSON held in a string included.

    Keys and non-string values are kept; the publication gate checks them.
    """
    if isinstance(value, Mapping):
        return {key: _redact_plain(item, named) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_plain(item, named) for item in value]
    if isinstance(value, str):
        nested = _nested_json(value)
        if nested is _MISSING:
            return _redact_text(value, named)
        redacted = _redact_plain(nested, named)
        return value if redacted == nested else _config_json(redacted)
    return value


def _public_config(
    config_json: str, private_sha256: str, named: Mapping[str, str]
) -> dict[str, str]:
    """Return the redacted config with its digest and the exact config's digest."""
    public = _config_json(_redact_plain(json.loads(config_json), named))
    return {
        "public_config_json": public,
        "public_config_sha256": hashlib.sha256(public.encode("utf-8")).hexdigest(),
        "private_config_sha256": private_sha256,
    }
