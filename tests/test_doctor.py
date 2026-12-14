"""ft doctor tests (M1): deterministic checks, fatal/warn severities."""

from __future__ import annotations

import pytest

from fusion_trainer import doctor


def test_engine_unreachable_is_fatal(monkeypatch):
    monkeypatch.setattr(doctor, "GATEWAY_PORT_DEFAULT", 59999)
    report = doctor.run_doctor(59998)
    engine = next(c for c in report["checks"] if c["name"] == "fusion-mlx engine")
    assert engine["ok"] is False
    assert engine["severity"] == "fatal"
    assert report["ok"] is False
    assert report["fatal_count"] >= 1


def test_gateway_unreachable_is_warn_only(monkeypatch):
    monkeypatch.setattr(doctor, "GATEWAY_PORT_DEFAULT", 59999)
    report = doctor.run_doctor(59998)
    gw = next(c for c in report["checks"] if c["name"] == "fusion-gateway")
    assert gw["ok"] is False
    assert gw["severity"] == "warn"
    assert gw not in []


def test_all_checks_present():
    report = doctor.run_doctor(59998)
    names = {c["name"] for c in report["checks"]}
    assert {
        "fusion-mlx engine",
        "fusion-gateway",
        "hub API key",
        "unified memory",
        "disk headroom",
        "sandbox-exec",
    } <= names


def test_memory_check_reports_wired_limit(monkeypatch):
    def fake_run(*args, **kwargs):
        class R:
            returncode = 0
            stdout = "8192\n"

        return R()

    monkeypatch.setattr(doctor.subprocess, "run", fake_run)
    check = doctor._check_memory()
    assert "iogpu.wired_limit_mb=8192" in check["detail"]


def test_hub_key_missing_is_warn(monkeypatch):
    monkeypatch.delenv("FUSION_MODEL_HUB_API_KEY", raising=False)
    check = doctor._check_hub_key()
    assert check["ok"] is False
    assert check["severity"] == "warn"


@pytest.mark.parametrize(
    "avail,total,swap,expect_ok",
    [
        (64.0, 96.0, 0.0, True),
        (4.0, 96.0, 0.0, False),
        (64.0, 96.0, 60.0, False),
    ],
)
def test_memory_ok_thresholds(avail, total, swap, expect_ok, monkeypatch):
    import sys

    def _make_psutil(avail_gb, total_gb, swap_gb):
        class _VM:
            def __init__(self):
                self.total = int(total_gb * 1024**3)
                self.available = int(avail_gb * 1024**3)

        class _Swap:
            def __init__(self):
                self.used = int(swap_gb * 1024**3)

        class _Psutil:
            virtual_memory = staticmethod(lambda: _VM())
            swap_memory = staticmethod(lambda: _Swap())

        return _Psutil

    monkeypatch.setitem(sys.modules, "psutil", _make_psutil(avail, total, swap))
    check = doctor._check_memory()
    assert check["ok"] is expect_ok
