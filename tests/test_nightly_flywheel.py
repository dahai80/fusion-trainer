"""NightlyFlywheel tests (#181): mocked lease + fns, thin-slice + canary paths."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from fusion_trainer import nightly_flywheel as nf
from fusion_trainer.cli import app

runner = CliRunner()


def _mk_export(tmp_path, n_pass=8, n_fail=2):
    results = tmp_path / "results" / "run1"
    results.mkdir(parents=True)
    recs = []
    for i in range(n_pass):
        recs.append(
            {
                "schema_version": 1,
                "task_id": f"t{i}",
                "passed": True,
                "messages": [
                    {"role": "user", "content": f"q{i}"},
                    {"role": "assistant", "content": f"a{i}"},
                ],
            }
        )
    for i in range(n_fail):
        recs.append(
            {
                "schema_version": 1,
                "task_id": f"f{i}",
                "passed": False,
                "messages": [{"role": "user", "content": f"q{i}"}],
            }
        )
    (results / "trajectories.json").write_text(
        "\n".join(json.dumps(r) for r in recs), encoding="utf-8"
    )
    return results


def _mk_summary(tmp_path, passed=30, total=30):
    p = tmp_path / "eval_summary.json"
    p.write_text(
        json.dumps(
            {
                "run_id": "eval-run-1",
                "arms": {
                    "fusion-harness": {
                        "total": total,
                        "passed": passed,
                        "pass_rate": passed / total,
                        "harness_errors": 0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return p


def _fake_lease(monkeypatch, deny=False, revoke=False):
    from fusion_trainer.lease import LeaseDeniedError, LeasePreemptedError

    class _Lease:
        def __init__(self, **kw):
            self.released = False
            if deny:
                raise LeaseDeniedError("engine busy")

        def poll_gate(self, step, on_preempt=None):
            if revoke:
                if on_preempt is not None:
                    on_preempt()
                raise LeasePreemptedError("preempted")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def release(self):
            self.released = True

    monkeypatch.setenv("TRAINING_MODE", "nightly")
    return _Lease


def test_round_happy_path(tmp_path, monkeypatch):
    import fusion_trainer.lease as lease_mod

    monkeypatch.setattr(lease_mod, "MemoryLeaseGuard", _fake_lease(monkeypatch))
    sft_calls, eval_calls = [], []

    def fake_sft(**kw):
        sft_calls.append(kw)
        return {"adapter_dir": str(tmp_path / "sft")}

    def fake_eval(**kw):
        eval_calls.append(kw)
        return {"summary": str(kw["summary_path"])}

    out = tmp_path / "out"
    result = nf.run_nightly_round(
        model="m-7b-4bit",
        results_dir=str(_mk_export(tmp_path)),
        cache_path=str(tmp_path / "fw"),
        output_dir=str(out),
        label="n1",
        summary_path=str(_mk_summary(tmp_path)),
        run_sft_fn=fake_sft,
        run_eval_fn=fake_eval,
        gateway_url="http://localhost:59993",
    )
    assert result["status"] == "promoted"
    assert len(sft_calls) == 1 and len(eval_calls) == 1
    assert result["canary"]["registered"] is False
    reg = json.loads((out / "nightly_sft.jsonl").read_text().splitlines()[0])
    assert "messages" in reg


def test_round_promote_verdict_uses_real_canary_consumer(tmp_path, monkeypatch):
    import fusion_trainer.lease as lease_mod

    monkeypatch.setattr(lease_mod, "MemoryLeaseGuard", _fake_lease(monkeypatch))
    calls = []

    def fake_verdict(gateway_url, model, adapter, verdict, traffic_share=0.1):
        calls.append((gateway_url, model, adapter, verdict, traffic_share))
        return {"registered": True, "action": "promoted"}

    monkeypatch.setattr("fusion_trainer.canary.apply_canary_verdict", fake_verdict)
    result = nf.run_nightly_round(
        model="m-7b-4bit",
        results_dir=str(_mk_export(tmp_path)),
        cache_path=str(tmp_path / "fw"),
        output_dir=str(tmp_path / "out"),
        label="n-verdict",
        summary_path=str(_mk_summary(tmp_path)),
        run_sft_fn=lambda **kw: {"adapter_dir": str(tmp_path / "sft")},
        run_eval_fn=lambda **kw: {"summary": str(kw["summary_path"])},
        gateway_url="http://localhost:59993",
        canary_verdict="promote",
    )
    assert result["canary"]["action"] == "promoted"
    assert calls == [
        ("http://localhost:59993", "m-7b-4bit", str(tmp_path / "sft"), "promote", 0.1)
    ]


def test_round_thin_slice_aborts(tmp_path, monkeypatch):
    import fusion_trainer.lease as lease_mod

    monkeypatch.setattr(lease_mod, "MemoryLeaseGuard", _fake_lease(monkeypatch))
    with pytest.raises(nf.NightlyFlywheelError, match="thin nightly slice"):
        nf.run_nightly_round(
            model="m",
            results_dir=str(_mk_export(tmp_path, n_pass=2, n_fail=1)),
            cache_path=str(tmp_path / "fw"),
            output_dir=str(tmp_path / "out"),
            label="n2",
            summary_path=str(tmp_path / "s.json"),
        )


def test_round_lease_denied(tmp_path, monkeypatch):
    import fusion_trainer.lease as lease_mod

    monkeypatch.setattr(
        lease_mod, "MemoryLeaseGuard", _fake_lease(monkeypatch, deny=True)
    )
    result = nf.run_nightly_round(
        model="m",
        results_dir=str(_mk_export(tmp_path)),
        cache_path=str(tmp_path / "fw"),
        output_dir=str(tmp_path / "out"),
        label="n3",
        summary_path=str(tmp_path / "s.json"),
    )
    assert result["status"] == "lease_denied"
    assert result["round"] is None


def test_round_training_mode_off_skips_lease(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAINING_MODE", "off")
    created = []
    import fusion_trainer.lease as lease_mod

    def _no_guard(*a, **kw):
        raise AssertionError("lease must not be acquired when TRAINING_MODE=off")

    monkeypatch.setattr(lease_mod, "MemoryLeaseGuard", _no_guard)
    result = nf.run_nightly_round(
        model="m",
        results_dir=str(_mk_export(tmp_path)),
        cache_path=str(tmp_path / "fw"),
        output_dir=str(tmp_path / "out"),
        label="n4",
        summary_path=str(_mk_summary(tmp_path)),
        run_sft_fn=lambda **kw: {"adapter_dir": "/tmp/adapter"},
        run_eval_fn=lambda **kw: {"summary": str(kw["summary_path"])},
    )
    assert result["status"] == "promoted"


def test_gate_discard_exits_3(tmp_path, monkeypatch):
    import fusion_trainer.lease as lease_mod

    monkeypatch.setattr(lease_mod, "MemoryLeaseGuard", _fake_lease(monkeypatch))
    cache = tmp_path / "fw"
    # default SFT runner would launch the real run_sft.sh — fake it
    monkeypatch.setattr(
        nf,
        "_default_run_sft",
        lambda **kw: {"adapter_dir": str(tmp_path / "out" / "sft")},
    )
    from fusion_trainer.flywheel import record_round

    record_round(
        str(cache),
        label="inc",
        checkpoint="/tmp/inc",
        summary_path=_mk_summary(tmp_path, passed=30, total=30),
        baseline=True,
    )
    post = _mk_summary(tmp_path, passed=5, total=30)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "flywheel",
            "nightly",
            "--model",
            "m-7b",
            "--results-dir",
            str(_mk_export(tmp_path)),
            "--cache-path",
            str(cache),
            "--output-dir",
            str(out),
            "--summary",
            str(post),
            "--label",
            "n5",
            "--gateway-url",
            "http://localhost:59993",
        ],
    )
    assert result.exit_code == 3
    assert "status=discarded" in result.output
