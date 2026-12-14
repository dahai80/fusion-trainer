"""Dataset profiler tests (M1): deterministic length stats + over-length guard."""

from __future__ import annotations

import json

import pytest

from fusion_trainer.dataset.profile import profile_dataset


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return str(path)


def test_profile_basic_distribution(tmp_path):
    rows = [
        {"messages": [{"role": "user", "content": "hi" * 100}]},
        {"messages": [{"role": "user", "content": "mid" * 500}]},
        {"messages": [{"role": "user", "content": "x" * 40_000}]},
    ]
    p = _write(tmp_path / "ds.jsonl", rows)
    report = profile_dataset(p, max_seq_length=4096)
    assert report["rows"] == 3
    assert report["malformed_rows"] == 0
    assert report["p50"] <= report["p95"] <= report["p99"] <= report["max"]
    assert report["over_length_rows"] == 1
    assert report["over_length_ratio"] == pytest.approx(1 / 3, abs=1e-3)
    assert report["suggestions"]


def test_profile_no_over_length(tmp_path):
    rows = [{"messages": [{"role": "user", "content": "short" * 10}]} for _ in range(5)]
    p = _write(tmp_path / "ok.jsonl", rows)
    report = profile_dataset(p, max_seq_length=4096)
    assert report["over_length_rows"] == 0
    assert report["suggestions"] == []


def test_profile_counts_malformed_lines(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(
        json.dumps({"messages": [{"role": "user", "content": "abc"}]})
        + "\n"
        + "not-json\n"
        + "[1, 2]\n",
        encoding="utf-8",
    )
    report = profile_dataset(str(p), max_seq_length=4096)
    assert report["rows"] == 1
    assert report["malformed_rows"] == 2


def test_profile_empty_file_raises(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        profile_dataset(str(p))


def test_profile_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        profile_dataset(str(tmp_path / "nope.jsonl"))


def test_profile_est_tokens_is_chars_over_four(tmp_path):
    content = "a" * 400  # 400 chars / 4 = 100 est tokens
    p = _write(
        tmp_path / "est.jsonl", [{"messages": [{"role": "user", "content": content}]}]
    )
    report = profile_dataset(str(p), max_seq_length=4096)
    assert report["p50"] == 100
