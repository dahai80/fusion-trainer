import copy
import hashlib
import json

import pytest

from fusion_trainer.joint.state import (
    adapter_weight_sha256,
    validate_resume_state,
    validate_state,
    write_json_atomic,
)


def test_atomic_write_replaces_complete_json(tmp_path):
    path = tmp_path / "state.json"
    write_json_atomic(path, {"round": 0})
    write_json_atomic(path, {"round": 1, "prompt": "new"})
    assert json.loads(path.read_text()) == {"round": 1, "prompt": "new"}
    assert not (tmp_path / "state.json.tmp").exists()


def test_adapter_weight_hash(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir(exist_ok=True)
    (adapter / "adapters.safetensors").write_bytes(b"weights")
    assert adapter_weight_sha256("") == ""
    assert adapter_weight_sha256(str(adapter)) == hashlib.sha256(b"weights").hexdigest()
    with pytest.raises(ValueError, match="adapters.safetensors"):
        adapter_weight_sha256(str(tmp_path / "missing"))


def _state(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir(exist_ok=True)
    (adapter / "adapters.safetensors").write_bytes(b"weights")
    return {
        "committed_round": 1,
        "rounds_completed": 1,
        "rounds": 2,
        "base_model": "model",
        "model_snapshot": "snapshot",
        "source_spec_sha256": "spec",
        "split_sha256": {"joint_select": "split"},
        "model_hashes": {"weights": {"model.safetensors": "hash"}},
        "incumbent": {
            "prompt": "prompt",
            "prompt_sha256": hashlib.sha256(b"prompt").hexdigest(),
            "adapter_path": str(adapter),
            "adapter_weight_sha256": adapter_weight_sha256(str(adapter)),
        },
        "anchor_levels": {"arithmetic": 0.5},
    }


def _resolved():
    return {
        "base_model": "model",
        "model_snapshot": "snapshot",
        "source_spec_sha256": "spec",
        "split_sha256": {"joint_select": "split"},
        "model_hashes": {"weights": {"model.safetensors": "hash"}},
        "rounds": 2,
    }


def test_resume_accepts_exact_committed_state(tmp_path):
    state = _state(tmp_path)
    validate_resume_state(state, _resolved(), expected_next_round=2)


def test_resume_continues_after_completed_rejected_round(tmp_path):
    state = _state(tmp_path)
    state["rounds_completed"] = 2
    state["rounds"] = 3
    resolved = _resolved()
    resolved["rounds"] = 3
    validate_resume_state(state, resolved, expected_next_round=3)


@pytest.mark.parametrize("committed,completed", [(2, 1), (3, 4), (-1, 1), (1, -1)])
def test_resume_rejects_invalid_progress_bounds(tmp_path, committed, completed):
    state = _state(tmp_path)
    state["committed_round"] = committed
    state["rounds_completed"] = completed
    with pytest.raises(ValueError, match="state|progress"):
        validate_resume_state(state, _resolved(), expected_next_round=2)


@pytest.mark.parametrize(
    "field",
    [
        "base_model",
        "model_snapshot",
        "source_spec_sha256",
        "split_sha256",
        "model_hashes",
    ],
)
def test_resume_rejects_identity_mismatch(tmp_path, field):
    state = _state(tmp_path)
    resolved = _resolved()
    resolved[field] = "changed"
    with pytest.raises(ValueError, match="resume"):
        validate_resume_state(state, resolved, expected_next_round=2)


def test_resume_rejects_prompt_and_adapter_changes(tmp_path):
    state = _state(tmp_path)
    state["incumbent"]["prompt"] = "changed"
    with pytest.raises(ValueError, match="prompt"):
        validate_resume_state(state, _resolved(), expected_next_round=2)
    state = _state(tmp_path)
    (tmp_path / "adapter" / "adapters.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="adapter"):
        validate_resume_state(state, _resolved(), expected_next_round=2)


def test_resume_identity_precedes_exhausted_budget(tmp_path):
    state = _state(tmp_path)
    state["rounds"] = 1
    state["model_hashes"] = "tampered"
    resolved = _resolved()
    resolved["rounds"] = 1
    with pytest.raises(ValueError, match="model_hashes"):
        validate_resume_state(state, resolved, expected_next_round=2)


def test_resume_rejects_missing_weights_wrong_round_and_exhaustion(tmp_path):
    state = _state(tmp_path)
    (tmp_path / "adapter" / "adapters.safetensors").unlink()
    with pytest.raises(ValueError, match="adapters.safetensors"):
        validate_resume_state(state, _resolved(), expected_next_round=2)
    with pytest.raises(ValueError, match="next round"):
        validate_resume_state(_state(tmp_path), _resolved(), expected_next_round=1)
    resolved = _resolved()
    resolved["rounds"] = 1
    exhausted = _state(tmp_path)
    exhausted["rounds"] = 1
    with pytest.raises(ValueError, match="exhausted"):
        validate_resume_state(exhausted, resolved, expected_next_round=2)


def test_state_rejects_parent_equal_to_candidate(tmp_path):
    state = _state(tmp_path)
    candidate = copy.deepcopy(state["incumbent"])
    with pytest.raises(ValueError, match="distinct"):
        validate_state(state, candidate=candidate)


def test_state_rejects_child_reusing_parent_adapter_path(tmp_path):
    state = _state(tmp_path)
    candidate = copy.deepcopy(state["incumbent"])
    candidate["prompt"] = "changed"
    candidate["prompt_sha256"] = hashlib.sha256(b"changed").hexdigest()
    with pytest.raises(ValueError, match="adapter path"):
        validate_state(state, candidate=candidate)


def test_state_rejects_rewritten_weights_at_existing_child_path(tmp_path):
    state = _state(tmp_path)
    child = tmp_path / "child"
    child.mkdir()
    (child / "adapters.safetensors").write_bytes(b"original")
    candidate = {
        **copy.deepcopy(state["incumbent"]),
        "adapter_path": str(child),
        "adapter_weight_sha256": adapter_weight_sha256(str(child)),
    }
    (child / "adapters.safetensors").write_bytes(b"rewritten")
    with pytest.raises(ValueError, match="adapter weight hash"):
        validate_state(state, candidate=candidate)
