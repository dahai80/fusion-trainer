# RFC-012 3a wiring (#176): the ROI verdict must reach gate_promotion in
# the production flywheel path — a statistical-pass candidate with an
# INCONCLUSIVE/absent ROI is never promoted via record_round.

import json

from typer.testing import CliRunner

from fusion_trainer.cli import app
from fusion_trainer.flywheel import record_round

runner = CliRunner()


def _summary(tmp_path, run_id, pass_rate, n=30):
    data = {
        "run_id": run_id,
        "models": {"fc-local": "m1"},
        "arms": {
            "fc-local": {
                "total": n,
                "passed": int(pass_rate * n),
                "pass_rate": pass_rate,
                "by_type": {"bugfix": {"total": 3, "passed": 1, "pass_rate": 0.3333}},
            }
        },
    }
    p = tmp_path / f"{run_id}-summary.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _seed_incumbent(tmp_path):
    record_round(
        str(tmp_path / "fw"),
        label="r0",
        checkpoint="ck0",
        summary_path=_summary(tmp_path, "r0", 0.5),
        baseline=True,
    )


def test_inconclusive_roi_blocks_statistical_pass_in_flywheel(tmp_path):
    _seed_incumbent(tmp_path)
    # Statistical pass: 30/30 vs incumbent 15/30 — Wilson CIs non-overlap.
    roi = {"verdict": "INCONCLUSIVE", "reason": "missing TPRT data"}
    entry = record_round(
        str(tmp_path / "fw"),
        label="r1",
        checkpoint="ck1",
        summary_path=_summary(tmp_path, "r1", 1.0),
        gate=True,
        gate_mode="wilson",
        roi=roi,
    )
    assert entry["status"] == "discarded"
    assert entry["roi_verdict"] == "INCONCLUSIVE"
    assert entry["roi_veto"]["blocked"] is True
    assert "ROI" in entry["gate_reason"]


def test_promote_roi_with_clean_thresholds_promotes(tmp_path):
    _seed_incumbent(tmp_path)
    roi = {
        "verdict": "PROMOTE",
        "pass_rate_delta_pp": 50.0,
        "tprt_compute_regression": 0.0,
        "anchor_ppl_delta": 0.0,
        "waste": 0.0,
    }
    entry = record_round(
        str(tmp_path / "fw"),
        label="r1",
        checkpoint="ck1",
        summary_path=_summary(tmp_path, "r1", 1.0),
        gate=True,
        gate_mode="wilson",
        roi=roi,
    )
    assert entry["status"] == "promoted"
    assert "roi_veto" not in entry


def test_legacy_call_without_roi_unaffected(tmp_path):
    _seed_incumbent(tmp_path)
    entry = record_round(
        str(tmp_path / "fw"),
        label="r1",
        checkpoint="ck1",
        summary_path=_summary(tmp_path, "r1", 1.0),
        gate=True,
        gate_mode="wilson",
    )
    assert entry["status"] == "promoted"
    assert entry["roi_verdict"] == ""


def test_require_roi_blocks_absent_roi(tmp_path):
    _seed_incumbent(tmp_path)
    entry = record_round(
        str(tmp_path / "fw"),
        label="r1",
        checkpoint="ck1",
        summary_path=_summary(tmp_path, "r1", 1.0),
        gate=True,
        gate_mode="wilson",
        require_roi=True,
    )
    assert entry["status"] == "discarded"
    assert entry["roi_verdict"] == "MISSING"


def test_cli_record_threads_roi_flag(tmp_path):
    _seed_incumbent(tmp_path)
    roi_path = tmp_path / "roi.json"
    roi_path.write_text(
        json.dumps({"verdict": "INCONCLUSIVE", "reason": "no anchor ppl"}),
        encoding="utf-8",
    )
    cache = str(tmp_path / "fw")
    result = runner.invoke(
        app,
        [
            "flywheel",
            "record",
            "--label",
            "r9",
            "--checkpoint",
            "ck9",
            "--summary",
            str(_summary(tmp_path, "r9", 1.0)),
            "--gate",
            "--gate-mode",
            "wilson",
            "--roi",
            str(roi_path),
            "--cache-path",
            cache,
        ],
    )
    assert result.exit_code == 0, result.output
    registry = json.loads((tmp_path / "fw" / "flywheel.json").read_text())
    entry = [e for e in registry["rounds"] if e["label"] == "r9"][0]
    assert entry["status"] == "discarded"
    assert entry["roi_verdict"] == "INCONCLUSIVE"


def test_cli_record_rejects_bad_roi_json(tmp_path):
    roi_path = tmp_path / "roi.json"
    roi_path.write_text("{not json", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "flywheel",
            "record",
            "--label",
            "r1",
            "--checkpoint",
            "ck1",
            "--summary",
            str(_summary(tmp_path, "r1", 1.0)),
            "--roi",
            str(roi_path),
        ],
    )
    assert result.exit_code == 1
    assert "not valid JSON" in result.output


def test_first_round_require_roi_blocks_absent(tmp_path):
    entry = record_round(
        str(tmp_path / "fw"),
        label="r1",
        checkpoint="ck1",
        summary_path=_summary(tmp_path, "r1", 1.0),
        gate=True,
        gate_mode="wilson",
        require_roi=True,
    )
    assert entry["status"] == "discarded"
    assert entry["roi_verdict"] == "MISSING"
    assert entry["roi_veto"]["blocked"] is True


def test_first_round_inconclusive_roi_discarded(tmp_path):
    roi = {"verdict": "INCONCLUSIVE", "reason": "no anchor data"}
    entry = record_round(
        str(tmp_path / "fw"),
        label="r1",
        checkpoint="ck1",
        summary_path=_summary(tmp_path, "r1", 1.0),
        gate=True,
        gate_mode="wilson",
        roi=roi,
    )
    assert entry["status"] == "discarded"
    assert entry["roi_verdict"] == "INCONCLUSIVE"


def test_first_round_clean_promote_roi_promotes(tmp_path):
    roi = {
        "verdict": "PROMOTE",
        "pass_rate_delta_pp": 50.0,
        "tprt_compute_regression": 0.0,
        "anchor_ppl_delta": 0.0,
        "waste": 0.0,
    }
    entry = record_round(
        str(tmp_path / "fw"),
        label="r1",
        checkpoint="ck1",
        summary_path=_summary(tmp_path, "r1", 1.0),
        gate=True,
        gate_mode="wilson",
        roi=roi,
    )
    assert entry["status"] == "promoted"
    assert entry["roi_verdict"] == "PROMOTE"


def test_first_round_legacy_no_roi_promotes(tmp_path):
    entry = record_round(
        str(tmp_path / "fw"),
        label="r1",
        checkpoint="ck1",
        summary_path=_summary(tmp_path, "r1", 1.0),
        gate=True,
        gate_mode="wilson",
    )
    assert entry["status"] == "promoted"
    assert entry["roi_verdict"] == ""


def test_regression_fallback_vetoed_by_inconclusive_roi():
    from fusion_trainer.promotion import gate_promotion

    candidate = {"pass_rate": 0.6, "passed": 30, "total": 30}
    incumbent = {"pass_rate": 0.5, "passed": 0, "total": 0}
    decision = gate_promotion(
        candidate, incumbent, roi={"verdict": "INCONCLUSIVE", "reason": "x"}
    )
    assert decision["gate_mode"] == "regression-fallback"
    assert decision["promoted"] is False
    assert decision["roi_veto"]["blocked"] is True
    assert "blocked by ROI" in decision["reason"]


def test_regression_fallback_legacy_promotes_without_roi():
    from fusion_trainer.promotion import gate_promotion

    candidate = {"pass_rate": 0.6, "passed": 30, "total": 30}
    incumbent = {"pass_rate": 0.5, "passed": 0, "total": 0}
    decision = gate_promotion(candidate, incumbent)
    assert decision["gate_mode"] == "regression-fallback"
    assert decision["promoted"] is True
