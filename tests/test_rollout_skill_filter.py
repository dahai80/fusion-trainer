"""Selector filter tests (#185): skill_id / prompt_version pass-through."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from fusion_trainer.cli import app
from fusion_trainer.dataset.rollout_ingest import (
    build_from_rollouts,
    filter_by_skill_and_version,
    skill_id_histogram,
)

runner = CliRunner()


def _rec(rollout_id, skill_id="", prompt_version="", reward=1.0):
    return {
        "schema_version": 1,
        "rollout_id": rollout_id,
        "model": "m-test",
        "skill_id": skill_id,
        "prompt_version": prompt_version,
        "prompt": f"q-{rollout_id}",
        "messages": [
            {"role": "user", "content": f"q-{rollout_id}"},
            {"role": "assistant", "content": f"a-{rollout_id}"},
        ],
        "outcome": {"score": reward, "signal": "task_success"},
    }


def _sink(tmp_path, recs):
    p = tmp_path / "sink.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    return p


def test_filter_no_selectors_returns_all():
    recs = [_rec("r1"), _rec("r2", skill_id="x"), _rec("r3", prompt_version="v2")]
    assert filter_by_skill_and_version(recs) == recs


def test_filter_by_skill_id_only():
    recs = [
        _rec("r1", skill_id="office.qbr"),
        _rec("r2", skill_id="office.other"),
        _rec("r3"),
    ]
    kept = filter_by_skill_and_version(recs, skill_id="office.qbr")
    assert [r["rollout_id"] for r in kept] == ["r1"]


def test_filter_by_prompt_version_only():
    recs = [
        _rec("r1", prompt_version="v1"),
        _rec("r2", prompt_version="v2"),
        _rec("r3"),
    ]
    kept = filter_by_skill_and_version(recs, prompt_version="v2")
    assert [r["rollout_id"] for r in kept] == ["r2"]


def test_filter_by_both_axes():
    recs = [
        _rec("r1", skill_id="a", prompt_version="v1"),
        _rec("r2", skill_id="a", prompt_version="v2"),
        _rec("r3", skill_id="b", prompt_version="v1"),
    ]
    kept = filter_by_skill_and_version(recs, skill_id="a", prompt_version="v1")
    assert [r["rollout_id"] for r in kept] == ["r1"]


def test_filter_missing_field_never_matches():
    recs = [_rec("r1"), _rec("r2", skill_id="a")]
    kept = filter_by_skill_and_version(recs, skill_id="a")
    assert [r["rollout_id"] for r in kept] == ["r2"]


def test_skill_id_histogram():
    recs = [
        _rec("r1", skill_id="office.qbr"),
        _rec("r2", skill_id="office.qbr"),
        _rec("r3", skill_id="office.doc"),
        _rec("r4"),
    ]
    assert skill_id_histogram(recs) == {"office.qbr": 2, "office.doc": 1}


def test_rollouts_to_sft_passthrough(tmp_path):
    from fusion_trainer.dataset.rollout_ingest import rollouts_to_sft

    recs = [
        _rec("r1", skill_id="office.qbr", prompt_version="v3"),
        _rec("r2"),
    ]
    samples = rollouts_to_sft(recs)
    assert samples[0]["skill_id"] == "office.qbr"
    assert samples[0]["prompt_version"] == "v3"
    assert "skill_id" not in samples[1]
    assert "prompt_version" not in samples[1]


def test_build_from_rollouts_with_selector(tmp_path):
    recs = [
        _rec("r1", skill_id="office.qbr"),
        _rec("r2", skill_id="office.qbr"),
        _rec("r3", skill_id="office.other"),
    ]
    sink = _sink(tmp_path, recs)
    out = tmp_path / "sft.jsonl"
    manifest = build_from_rollouts(sink, out, skill_id="office.qbr")
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 2
    assert all(r["skill_id"] == "office.qbr" for r in rows)
    assert manifest["skill_id_selector"] == "office.qbr"
    assert manifest["skill_id_histogram"] == {"office.qbr": 2}


def test_build_from_rollouts_zero_match_raises(tmp_path):
    sink = _sink(tmp_path, [_rec("r1", skill_id="a")])
    with pytest.raises(Exception, match="matched 0"):
        build_from_rollouts(sink, tmp_path / "o.jsonl", skill_id="nope")


def test_cli_from_rollouts_skill_filter(tmp_path):
    recs = [
        _rec("r1", skill_id="office.qbr", prompt_version="v1"),
        _rec("r2", skill_id="office.other", prompt_version="v1"),
    ]
    sink = _sink(tmp_path, recs)
    out = tmp_path / "sft.jsonl"
    result = runner.invoke(
        app,
        [
            "datasets",
            "from-rollouts",
            "--sink",
            str(sink),
            "--output",
            str(out),
            "--skill-id",
            "office.qbr",
            "--prompt-version",
            "v1",
        ],
    )
    assert result.exit_code == 0, result.output
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["skill_id"] == "office.qbr"
    assert rows[0]["prompt_version"] == "v1"


def test_cli_from_rollouts_no_selectors_keeps_all(tmp_path):
    recs = [_rec("r1"), _rec("r2", skill_id="a"), _rec("r3", prompt_version="v1")]
    sink = _sink(tmp_path, recs)
    out = tmp_path / "sft.jsonl"
    result = runner.invoke(
        app,
        ["datasets", "from-rollouts", "--sink", str(sink), "--output", str(out)],
    )
    assert result.exit_code == 0
    rows = out.read_text().splitlines()
    assert len(rows) == 3
