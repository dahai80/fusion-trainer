import pytest

from tests.test_sft_trainer import _make_config, _patch_mlx_client
from fusion_trainer.sft.trainer import SFTTrainer


@pytest.fixture
def captured_precheck(monkeypatch):
    calls = []

    def fake_precheck(**kwargs):
        calls.append(kwargs)
        return {
            "ok": True,
            "estimate_gb": 1.0,
            "available_gb": 100.0,
            "budget_gb": 100.0,
            "suggestions": [],
        }

    monkeypatch.setattr("fusion_trainer.memory_guard.precheck", fake_precheck)
    return calls


def _run_one(method, quant_bits, tmp_path, monkeypatch, captured_precheck):
    cfg = _make_config(
        method=method,
        cache_path=str(tmp_path),
        num_epochs=1,
        model="Qwen--Qwen3-8B",
    )
    cfg.sft.quant_bits = quant_bits
    trainer = SFTTrainer(cfg)
    train_loader = [{"input": "q", "output": "a"}]
    _patch_mlx_client(monkeypatch, tmp_path=tmp_path)
    trainer._run_training(train_loader, [])
    assert captured_precheck, "precheck was not called"
    return captured_precheck[0]


def test_lora_passes_quant_bits_zero(tmp_path, monkeypatch, captured_precheck):
    call = _run_one("lora", 4, tmp_path, monkeypatch, captured_precheck)
    assert call["quant_bits"] == 0


def test_full_passes_quant_bits_zero(tmp_path, monkeypatch, captured_precheck):
    call = _run_one("full", 4, tmp_path, monkeypatch, captured_precheck)
    assert call["quant_bits"] == 0


def test_dora_passes_quant_bits_zero(tmp_path, monkeypatch, captured_precheck):
    call = _run_one("dora", 4, tmp_path, monkeypatch, captured_precheck)
    assert call["quant_bits"] == 0


def test_qlora_passes_configured_quant_bits(tmp_path, monkeypatch, captured_precheck):
    call = _run_one("qlora", 4, tmp_path, monkeypatch, captured_precheck)
    assert call["quant_bits"] == 4


def test_qdora_passes_configured_quant_bits(tmp_path, monkeypatch, captured_precheck):
    call = _run_one("qdora", 8, tmp_path, monkeypatch, captured_precheck)
    assert call["quant_bits"] == 8
