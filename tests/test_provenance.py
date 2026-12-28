"""Training-manifest provenance tests (P49 trainer side)."""

import dataclasses
import hashlib
import json

import pytest

from fusion_trainer.config import SFTConfig
from fusion_trainer.provenance import (
    build_training_manifest,
    file_sha256,
    manifest_sha256,
    write_training_manifest,
)


def _write(tmp_path, name, payload: bytes):
    p = tmp_path / name
    p.write_bytes(payload)
    return p


def test_file_sha256_streams_known_content(tmp_path):
    p = _write(tmp_path, "adapters.safetensors", b"abc")
    assert file_sha256(p) == hashlib.sha256(b"abc").hexdigest()


def test_manifest_contains_adapter_sha_and_config_sha(tmp_path):
    adapter = _write(tmp_path, "adapters.safetensors", b"weights")
    cfg = SFTConfig(model="qwen-0.8b")
    m = build_training_manifest(
        adapter_dir=tmp_path,
        base_model_id="qwen-0.8b",
        config=cfg,
        trainer_commit="deadbeef",
    )
    assert m["adapter_sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert m["base_model_id"] == "qwen-0.8b"
    assert m["trainer_commit"] == "deadbeef"
    canonical = json.dumps(dataclasses.asdict(cfg), sort_keys=True)
    assert m["trainer_config_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()


def test_manifest_hashes_dataset_source(tmp_path):
    adapter = _write(tmp_path, "adapters.safetensors", b"w")
    data = _write(tmp_path, "data.jsonl", b'{"text":"a"}\n{"text":"b"}\n')
    m = build_training_manifest(
        adapter_dir=tmp_path,
        base_model_id="m",
        config=SFTConfig(),
        data_sources=[{"source_id": "sft/path", "path": str(data)}],
    )
    src = m["training_data_sources"][0]
    assert src["source_id"] == "sft/path"
    assert (
        src["content_sha256"]
        == hashlib.sha256(b'{"text":"a"}\n{"text":"b"}\n').hexdigest()
    )
    assert src["n_bytes"] == data.stat().st_size


def test_manifest_missing_adapter_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_training_manifest(
            adapter_dir=tmp_path,
            base_model_id="m",
            config=SFTConfig(),
        )


def test_manifest_sha_detects_tamper(tmp_path):
    adapter = _write(tmp_path, "adapters.safetensors", b"w")
    m = build_training_manifest(
        adapter_dir=tmp_path, base_model_id="m", config=SFTConfig()
    )
    s1 = manifest_sha256(m)
    m2 = dict(m)
    m2["base_model_id"] = "other-model"
    assert manifest_sha256(m2) != s1
    assert manifest_sha256(dict(m)) == s1


def test_write_training_manifest_roundtrip(tmp_path):
    _write(tmp_path, "adapters.safetensors", b"w")
    m = build_training_manifest(
        adapter_dir=tmp_path, base_model_id="m", config=SFTConfig()
    )
    m["manifest_sha256"] = manifest_sha256(m)
    path = write_training_manifest(tmp_path, m)
    loaded = json.loads(path.read_text())
    assert loaded["manifest_sha256"] == m["manifest_sha256"]
    assert manifest_sha256(loaded) == m["manifest_sha256"]


def test_gate_ref_and_effect_summary_pass_through(tmp_path):
    _write(tmp_path, "adapters.safetensors", b"w")
    m = build_training_manifest(
        adapter_dir=tmp_path,
        base_model_id="m",
        config=SFTConfig(),
        gate_ref={"run_id": "r1", "committed_round": 1},
        effect_summary={"completion_hash_equal": False},
    )
    assert m["gate_ref"] == {"run_id": "r1", "committed_round": 1}
    assert m["effect_summary"] == {"completion_hash_equal": False}


def test_emit_training_manifest_wires_record(tmp_path):
    from types import SimpleNamespace

    from fusion_trainer.run_record import RunRecord
    from fusion_trainer.sft.trainer import SFTTrainer

    _write(tmp_path, "adapters.safetensors", b"weights")
    data = _write(tmp_path, "data.jsonl", b'{"text":"a"}\n')
    stub = SimpleNamespace(
        _loader=SimpleNamespace(_resolve_path=lambda **kw: str(data)),
        dataset_cfg=SimpleNamespace(path="", hub_dataset=""),
        config=SimpleNamespace(model_hub_path=""),
        sft_cfg=SFTConfig(model="qwen-0.8b"),
    )
    rec = RunRecord(tmp_path)
    rec.start(model="qwen-0.8b")
    SFTTrainer._emit_training_manifest(stub, rec, str(tmp_path))
    tm = rec.data["training_manifest"]
    assert tm["adapter_sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert tm["n_data_sources"] == 1
    manifest = json.loads((tmp_path / "training_manifest.json").read_text())
    assert manifest["manifest_sha256"] == tm["manifest_sha256"]


def test_emit_training_manifest_missing_weights_records_error(tmp_path):
    from types import SimpleNamespace

    from fusion_trainer.run_record import RunRecord
    from fusion_trainer.sft.trainer import SFTTrainer

    stub = SimpleNamespace(
        _loader=SimpleNamespace(_resolve_path=lambda **kw: ""),
        dataset_cfg=SimpleNamespace(path="", hub_dataset=""),
        config=SimpleNamespace(model_hub_path=""),
        sft_cfg=SFTConfig(model="m"),
    )
    rec = RunRecord(tmp_path)
    SFTTrainer._emit_training_manifest(stub, rec, str(tmp_path))
    assert "error" in rec.data["training_manifest"]
