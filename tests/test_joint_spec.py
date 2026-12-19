import copy
import hashlib
import json
from pathlib import Path

import pytest

from fusion_trainer.joint.spec import load_spec, resolve_spec, validate_spec

SMOKE_SPEC = Path(
    "/Users/dahai/fusion/rsi-research/bench/p7_joint_smoke_spec.json"
)
SPLITS = ("prompt_train", "adapter_train", "joint_select", "anchor")


@pytest.fixture
def spec():
    return json.loads(SMOKE_SPEC.read_text())


@pytest.fixture
def model_snapshot(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type":"test"}')
    (snapshot / "tokenizer_config.json").write_text('{"tokenizer_class":"test"}')
    (snapshot / "model.safetensors").write_bytes(b"weights")

    def fake_download(repo_id, revision, local_files_only):
        assert repo_id == "mlx-community/Qwen3.5-0.8B-MLX-8bit"
        assert revision == "45917392c34ba9b095b192a5acfad126ab764ed9"
        assert local_files_only is True
        return str(snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    return snapshot


def test_smoke_spec_has_disjoint_fixed_splits(spec):
    loaded = load_spec(SMOKE_SPEC)
    assert [len(loaded[name]) for name in SPLITS] == [8, 8, 32, 4]
    fixtures = [item for name in SPLITS for item in loaded[name]]
    assert len({item["id"] for item in fixtures}) == 52
    assert len({item["question"] for item in fixtures}) == 52
    assert all(item["name"] == item["id"] for item in fixtures)


def test_resolve_records_model_and_split_hashes(spec, model_snapshot):
    resolved = resolve_spec(spec, spec_path=SMOKE_SPEC)
    assert resolved["base_model"] == spec["base_model"]
    assert resolved["model_snapshot"] == spec["model_snapshot"]
    assert resolved["model_path"] == str(model_snapshot)
    assert resolved["model_hashes"]["config.json"]
    assert resolved["model_hashes"]["tokenizer_config.json"]
    assert resolved["model_hashes"]["weights"]["model.safetensors"]
    assert set(resolved["split_sha256"]) == set(SPLITS)
    assert resolved["source_spec_sha256"] == hashlib.sha256(
        SMOKE_SPEC.read_bytes()
    ).hexdigest()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value["prompt_train"].__setitem__(
            1, copy.deepcopy(value["prompt_train"][0])
        ),
        lambda value: value["prompt_train"][1].__setitem__(
            "question", value["prompt_train"][0]["question"]
        ),
        lambda value: value["prompt_train"][0].pop("answer"),
        lambda value: value["prompt_train"][0].__setitem__("answer", "five"),
        lambda value: [item.__setitem__("domain", "missing") for item in value["anchor"]],
        lambda value: value.__setitem__("base_model", "other/model"),
        lambda value: value.__setitem__("model_snapshot", "0" * 40),
        lambda value: value["prompt"].__setitem__("rounds", 0),
        lambda value: value["adapter"].__setitem__("group_size", -1),
        lambda value: value.__setitem__("rounds", 0),
        lambda value: value["adapter"].__setitem__("backend", "grpo"),
        lambda value: value["evaluation"].__setitem__("temperature", 0.1),
    ],
)
def test_invalid_specs_fail_before_model_resolution(spec, mutate):
    mutate(spec)
    with pytest.raises(ValueError):
        load_spec_from_value(spec)


def load_spec_from_value(value):
    return validate_spec(value)
