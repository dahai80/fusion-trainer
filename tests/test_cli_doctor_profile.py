"""CLI tests: ft doctor + ft datasets profile (M1)."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from fusion_trainer.cli import app

runner = CliRunner()


def test_datasets_profile_report(tmp_path):
    p = tmp_path / "ds.jsonl"
    rows = [{"messages": [{"role": "user", "content": "a" * 400}]} for _ in range(4)]
    rows.append({"messages": [{"role": "user", "content": "b" * 40_000}]})
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    result = runner.invoke(app, ["datasets", "profile", str(p), "--max-seq", "4096"])
    assert result.exit_code == 0
    assert "rows:            5" in result.output
    assert "over length:     1 rows" in result.output
    assert "suggestion:" in result.output


def test_datasets_profile_json(tmp_path):
    p = tmp_path / "ds.jsonl"
    p.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hello" * 20}]}),
        encoding="utf-8",
    )
    result = runner.invoke(app, ["datasets", "profile", str(p), "--json"])
    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["rows"] == 1
    assert report["over_length_rows"] == 0


def test_datasets_profile_missing_file(tmp_path):
    result = runner.invoke(app, ["datasets", "profile", str(tmp_path / "no.jsonl")])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_doctor_fatal_engine_exit_1(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_PORT", "59998")
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "[FAIL] fusion-mlx engine" in result.output
    assert "fatal check(s) failed" in result.output
