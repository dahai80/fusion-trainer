from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PINNED_MODEL = "mlx-community/Qwen3.5-0.8B-MLX-8bit"
PINNED_SNAPSHOT = "45917392c34ba9b095b192a5acfad126ab764ed9"
SPLITS = ("prompt_train", "adapter_train", "joint_select", "anchor")
SPLIT_SIZES = dict(zip(SPLITS, (8, 8, 32, 4), strict=True))
_POSITIVE_BUDGETS = {
    "prompt": (
        "rounds",
        "trials",
        "min_pairs",
        "proposer_max_tokens",
        "scorer_max_tokens",
    ),
    "adapter": (
        "iterations",
        "group_size",
        "top_k",
        "ppo_epochs",
        "batch_size",
        "response_length",
        "max_seq_length",
        "lora_rank",
    ),
    "evaluation": ("max_tokens", "min_n", "permutation_seed"),
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    return _sha256_bytes(encoded)


def validate_spec(spec: dict) -> dict:
    if not isinstance(spec, dict) or spec.get("schema_version") != 1:
        raise ValueError("joint spec schema_version must be 1")
    if spec.get("base_model") != PINNED_MODEL:
        raise ValueError(f"joint spec requires pinned model {PINNED_MODEL}")
    if spec.get("model_snapshot") != PINNED_SNAPSHOT:
        raise ValueError(f"joint spec requires pinned snapshot {PINNED_SNAPSHOT}")
    if (
        not isinstance(spec.get("incumbent_prompt"), str)
        or not spec["incumbent_prompt"].strip()
    ):
        raise ValueError("incumbent_prompt must be nonempty")
    if (
        not isinstance(spec.get("rounds"), int)
        or isinstance(spec.get("rounds"), bool)
        or spec["rounds"] < 1
    ):
        raise ValueError("rounds must be at least one")
    if not isinstance(spec.get("seed"), int) or isinstance(spec.get("seed"), bool):
        raise ValueError("seed must be an integer")
    if not isinstance(spec.get("mlx_port"), int) or not 1 <= spec["mlx_port"] <= 65535:
        raise ValueError("mlx_port must be a valid TCP port")
    if spec.get("adapter", {}).get("backend") != "rft":
        raise ValueError("joint runner supports only adapter.backend=rft")
    if spec.get("adapter", {}).get("reward_mode") != "math":
        raise ValueError("joint runner requires adapter.reward_mode=math")
    if spec.get("evaluation", {}).get("temperature") != 0:
        raise ValueError("joint evaluation temperature must be zero")
    if spec.get("evaluation", {}).get("min_n") != 32:
        raise ValueError("joint evaluation min_n must be 32")
    for section, names in _POSITIVE_BUDGETS.items():
        for name in names:
            value = spec.get(section, {}).get(name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{section}.{name} must be a positive integer")
    for name in ("learning_rate", "lora_alpha", "reward_scale", "reward_alpha"):
        value = spec["adapter"].get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"adapter.{name} must be finite")
        if value <= 0:
            raise ValueError(f"adapter.{name} must be positive")
    for name in ("alpha", "anchor_tol"):
        value = spec["evaluation"].get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"evaluation.{name} must be finite")
        if value < 0:
            raise ValueError(f"evaluation.{name} must be nonnegative")
    if not 0 < spec["evaluation"]["alpha"] < 1:
        raise ValueError("evaluation.alpha must be strictly between zero and one")
    initial_adapter_path = spec.get("initial_adapter_path", "")
    if not isinstance(initial_adapter_path, str):
        raise ValueError("initial_adapter_path must be a string")
    if initial_adapter_path and not Path(initial_adapter_path).is_absolute():
        raise ValueError("initial_adapter_path must be absolute")
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    result = copy.deepcopy(spec)

    def _validate_fixture(fixture: dict) -> None:
        if not isinstance(fixture, dict):
            raise ValueError("fixture must be an object")
        fixture_id = fixture.get("id")
        domain = fixture.get("domain")
        question = fixture.get("question")
        answer = fixture.get("answer")
        if not all(
            isinstance(v, str) and v.strip() for v in (fixture_id, domain, question)
        ):
            raise ValueError("fixture id/domain/question must be nonempty strings")
        if isinstance(answer, bool) or not isinstance(answer, (int, float)):
            raise ValueError("fixture answer must be numeric")
        if not math.isfinite(answer):
            raise ValueError("fixture answer must be finite")
        if fixture_id in seen_ids:
            raise ValueError(f"duplicate fixture id: {fixture_id}")
        if question in seen_questions:
            raise ValueError(f"duplicate fixture question: {question}")
        seen_ids.add(fixture_id)
        seen_questions.add(question)
        fixture["name"] = fixture_id

    for split in SPLITS:
        expected_size = SPLIT_SIZES[split]
        fixtures = result.get(split)
        if split == "adapter_train":
            # P7 accepted-run 2026-12-20 diagnosis: an 8-fixture SFT set is
            # below the effective-training floor for the pinned 0.8B base
            # (candidate adapters were behaviorally inert). Allow larger
            # adapter_train splits in multiples of 8 while the other gated
            # splits stay pinned; 8 remains valid for the frozen specs.
            size = len(fixtures) if isinstance(fixtures, list) else -1
            if size < expected_size or size > 64 or size % 8:
                raise ValueError(
                    "adapter_train must contain 8..64 fixtures in multiples of 8"
                )
        elif not isinstance(fixtures, list) or len(fixtures) != expected_size:
            raise ValueError(f"{split} must contain exactly {expected_size} fixtures")
        for fixture in fixtures or []:
            _validate_fixture(fixture)
    effect_probe = result.get("effect_probe")
    if effect_probe is not None:
        if not isinstance(effect_probe, dict):
            raise ValueError("effect_probe must be an object")
        probe_fixtures = effect_probe.get("fixtures")
        if not isinstance(probe_fixtures, list) or not probe_fixtures:
            raise ValueError("effect_probe.fixtures must be a nonempty list")
        minimum = effect_probe.get("min_differing", 1)
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1:
            raise ValueError("effect_probe.min_differing must be a positive integer")
        if minimum > len(probe_fixtures):
            raise ValueError(
                "effect_probe.min_differing must not exceed the fixture count"
            )
        effect_probe.setdefault("min_differing", 1)
        for fixture in probe_fixtures:
            _validate_fixture(fixture)
    joint_domains = {item["domain"] for item in result["joint_select"]}
    anchor_domains = {item["domain"] for item in result["anchor"]}
    if not joint_domains <= anchor_domains:
        raise ValueError("anchor split must cover every joint_select domain")
    return result


def load_spec(path: str | Path) -> dict:
    spec_path = Path(path)
    try:
        value = json.loads(spec_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid joint spec {spec_path}: {exc}") from exc
    logger.info("Validating joint spec %s", spec_path)
    return validate_spec(value)


def _resolve_model_path(spec: dict, allow_model_download: bool) -> Path:
    from huggingface_hub import snapshot_download

    previous_endpoint = os.environ.get("HF_ENDPOINT")
    if allow_model_download:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    try:
        path = snapshot_download(
            repo_id=spec["base_model"],
            revision=spec["model_snapshot"],
            local_files_only=not allow_model_download,
        )
    except Exception as exc:
        raise ValueError(
            f"pinned model snapshot is unavailable: {spec['base_model']}@"
            f"{spec['model_snapshot']}: {exc}"
        ) from exc
    finally:
        if previous_endpoint is None:
            os.environ.pop("HF_ENDPOINT", None)
        else:
            os.environ["HF_ENDPOINT"] = previous_endpoint
    return Path(path)


def resolve_spec(
    spec: dict,
    *,
    spec_path: Path,
    allow_model_download: bool = False,
) -> dict:
    result = validate_spec(spec)
    spec_path = Path(spec_path).resolve()
    model_path = _resolve_model_path(result, allow_model_download).resolve()
    config_path = model_path / "config.json"
    tokenizer_path = model_path / "tokenizer_config.json"
    for required in (config_path, tokenizer_path):
        if not required.is_file():
            raise ValueError(f"pinned model snapshot is missing {required.name}")
    weight_paths = sorted(model_path.glob("*.safetensors"))
    if not weight_paths:
        raise ValueError("pinned model snapshot has no safetensors weights")
    result["spec_path"] = str(spec_path)
    result["source_spec_sha256"] = _sha256_file(spec_path)
    result["split_sha256"] = {name: _canonical_hash(result[name]) for name in SPLITS}
    result["model_path"] = str(model_path)
    result["model_hashes"] = {
        "config.json": _sha256_file(config_path),
        "tokenizer_config.json": _sha256_file(tokenizer_path),
        "weights": {path.name: _sha256_file(path) for path in weight_paths},
    }
    logger.info(
        "Resolved joint spec %s model=%s snapshot=%s",
        result["source_spec_sha256"],
        result["base_model"],
        result["model_snapshot"],
    )
    return result
