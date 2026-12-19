from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def write_json_atomic(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    logger.info("Atomically wrote joint state %s", path)


def adapter_weight_sha256(adapter_path: str) -> str:
    if not adapter_path:
        return ""
    weights = Path(adapter_path) / "adapters.safetensors"
    if not weights.is_file():
        raise ValueError(f"adapter has no adapters.safetensors: {weights}")
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_incumbent(incumbent: dict) -> None:
    if not isinstance(incumbent, dict):
        raise ValueError("state incumbent must be an object")
    prompt = incumbent.get("prompt", "")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("state incumbent prompt is missing")
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    if incumbent.get("prompt_sha256") != prompt_hash:
        raise ValueError("state incumbent prompt hash mismatch")
    adapter_path = incumbent.get("adapter_path", "")
    if not isinstance(adapter_path, str):
        raise ValueError("state incumbent adapter path must be a string")
    if adapter_path and not Path(adapter_path).is_absolute():
        raise ValueError("state incumbent adapter path must be absolute")
    expected_hash = adapter_weight_sha256(adapter_path)
    if incumbent.get("adapter_weight_sha256", "") != expected_hash:
        raise ValueError("state incumbent adapter weight hash mismatch")


def validate_state(state: dict, *, candidate: dict | None = None) -> None:
    if (
        not isinstance(state.get("committed_round"), int)
        or state["committed_round"] < 0
    ):
        raise ValueError("state committed_round must be nonnegative")
    _validate_incumbent(state.get("incumbent", {}))
    if candidate is not None:
        _validate_incumbent(candidate)
        incumbent = state["incumbent"]
        if candidate["prompt_sha256"] == incumbent["prompt_sha256"] and candidate.get(
            "adapter_weight_sha256", ""
        ) == incumbent.get("adapter_weight_sha256", ""):
            raise ValueError("candidate must be distinct from its parent incumbent")
        parent_path = incumbent.get("adapter_path", "")
        child_path = candidate.get("adapter_path", "")
        if (
            parent_path
            and child_path
            and Path(parent_path).resolve() == Path(child_path).resolve()
        ):
            raise ValueError(
                "candidate adapter path must differ from its parent adapter path"
            )


def validate_resume_state(
    state: dict,
    resolved: dict,
    *,
    expected_next_round: int,
) -> None:
    validate_state(state)
    committed_round = state["committed_round"]
    completed = state.get("rounds_completed")
    if (
        not isinstance(completed, int)
        or not 0 <= committed_round <= completed <= resolved["rounds"]
        or state.get("rounds") != resolved["rounds"]
    ):
        raise ValueError("resume progress bounds are invalid")
    if expected_next_round != completed + 1:
        raise ValueError(
            f"resume next round mismatch: state completes {completed}, "
            f"expected {expected_next_round}"
        )
    for field in (
        "base_model",
        "model_snapshot",
        "source_spec_sha256",
        "split_sha256",
        "model_hashes",
    ):
        if state.get(field) != resolved.get(field):
            raise ValueError(f"resume identity mismatch: {field}")
    if expected_next_round > resolved["rounds"]:
        raise ValueError("resume round budget exhausted")
    logger.info(
        "Validated joint resume state committed_round=%d next_round=%d",
        committed_round,
        expected_next_round,
    )
