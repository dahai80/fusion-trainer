import copy
import hashlib
import json
from pathlib import Path

import pytest

from fusion_trainer.joint.spec import load_spec, resolve_spec, validate_spec

SMOKE_SPEC = Path(__file__).parent / "fixtures" / "p7_joint_smoke_spec.json"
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
    assert (
        resolved["source_spec_sha256"]
        == hashlib.sha256(SMOKE_SPEC.read_bytes()).hexdigest()
    )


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
        lambda value: [
            item.__setitem__("domain", "missing") for item in value["anchor"]
        ],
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


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "section,name",
    [
        ("adapter", "learning_rate"),
        ("adapter", "lora_alpha"),
        ("adapter", "reward_scale"),
        ("adapter", "reward_alpha"),
        ("evaluation", "alpha"),
        ("evaluation", "anchor_tol"),
    ],
)
def test_nonfinite_numeric_settings_are_rejected(spec, section, name, bad):
    spec[section][name] = bad
    with pytest.raises(ValueError, match="finite"):
        validate_spec(spec)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_fixture_answers_are_rejected(spec, bad):
    spec["prompt_train"][0]["answer"] = bad
    with pytest.raises(ValueError, match="finite"):
        validate_spec(spec)


@pytest.mark.parametrize("bad", [0, 1, -0.1, 1.1])
def test_gate_alpha_is_strictly_between_zero_and_one(spec, bad):
    spec["evaluation"]["alpha"] = bad
    with pytest.raises(ValueError, match="alpha"):
        validate_spec(spec)


def test_initial_adapter_path_must_be_absolute_when_present(spec):
    spec["initial_adapter_path"] = "relative/adapter"
    with pytest.raises(ValueError, match="absolute"):
        validate_spec(spec)


def load_spec_from_value(value):
    return validate_spec(value)


def _probe_fixture(idx, offset=0):
    a = 300 + offset * 40 + idx * 7
    b = 3 + idx
    return {
        "id": f"probe-{idx}",
        "domain": "arithmetic",
        "question": f"Compute {a} + {b}. Return only the integer answer.",
        "answer": a + b,
    }


def _enlarged_adapter_train(spec, count):
    return [
        {
            "id": f"big-{idx}",
            "domain": "arithmetic",
            "question": f"Compute {500 + idx} + {2 + idx}. Return only the integer answer.",
            "answer": 500 + idx + 2 + idx,
        }
        for idx in range(count)
    ]


def test_adapter_train_allows_enlarged_multiple_of_eight(spec):
    spec["adapter_train"] = _enlarged_adapter_train(spec, 32)
    loaded = validate_spec(spec)
    assert len(loaded["adapter_train"]) == 32


@pytest.mark.parametrize("count", [4, 12, 72])
def test_adapter_train_rejects_invalid_sizes(spec, count):
    spec["adapter_train"] = _enlarged_adapter_train(spec, count)
    with pytest.raises(ValueError, match="adapter_train"):
        validate_spec(spec)


def test_effect_probe_absent_by_default(spec):
    loaded = validate_spec(spec)
    assert "effect_probe" not in loaded


def test_effect_probe_valid_section_passes(spec):
    spec["effect_probe"] = {
        "fixtures": [_probe_fixture(0), _probe_fixture(1)],
        "min_differing": 1,
    }
    loaded = validate_spec(spec)
    assert len(loaded["effect_probe"]["fixtures"]) == 2
    assert loaded["effect_probe"]["fixtures"][0]["name"] == "probe-0"


def test_effect_probe_min_differing_defaults_to_one(spec):
    spec["effect_probe"] = {"fixtures": [_probe_fixture(0)]}
    loaded = validate_spec(spec)
    assert loaded["effect_probe"]["min_differing"] == 1


def test_effect_probe_rejects_question_overlap_with_splits(spec):
    spec["effect_probe"] = {
        "fixtures": [dict(spec["adapter_train"][0], id="probe-dup")],
    }
    with pytest.raises(ValueError, match="duplicate fixture question"):
        validate_spec(spec)


def test_effect_probe_rejects_duplicate_probe_ids(spec):
    spec["effect_probe"] = {
        "fixtures": [_probe_fixture(0), dict(_probe_fixture(1), id="probe-0")],
    }
    with pytest.raises(ValueError, match="duplicate fixture id"):
        validate_spec(spec)


def test_effect_probe_rejects_bad_min_differing(spec):
    for bad in [0, -1, 3]:
        spec["effect_probe"] = {
            "fixtures": [_probe_fixture(0), _probe_fixture(1)],
            "min_differing": bad,
        }
        with pytest.raises(ValueError, match="min_differing"):
            validate_spec(spec)


def test_effect_probe_rejects_empty_or_missing_fixtures(spec):
    for bad in [[], None]:
        spec["effect_probe"] = {"fixtures": bad}
        with pytest.raises(ValueError, match="effect_probe"):
            validate_spec(spec)


def test_effect_probe_rejects_nonpositive_fixture_answers(spec):
    probe = _probe_fixture(0)
    probe["answer"] = "41"
    spec["effect_probe"] = {"fixtures": [probe]}
    with pytest.raises(ValueError, match="answer"):
        validate_spec(spec)
