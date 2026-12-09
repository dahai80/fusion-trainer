# RFC-012 3b wiring (#177): operators produce an episode batch export via
# the CLI without writing Python; replaying into a clean directory
# reproduces byte-identical manifest hashes.

import hashlib
import json

from typer.testing import CliRunner

from fusion_trainer.cli import app

runner = CliRunner()

THRESHOLDS = {"sft": 3, "dpo": 2}


def _fixture_records():
    return [
        _ep("e1", "t1", "g1", "p1"),
        _ep("e2", "t2", "g1", "p1", outcome="fail"),
        _ep("e3", "t3", "g2", "p3"),
        _ep("e4", "t4", "g3", "p4"),
        _ep("e5", "t5", "g3", "p4", outcome="fail"),
    ]


def _ep(episode_id, task_id, pair_group, prompt, outcome="pass"):
    return {
        "schema_version": 1,
        "episode_id": episode_id,
        "task_id": task_id,
        "task_family": f"fam-{task_id}",
        "domain": "office",
        "outcome": outcome,
        "prompt": prompt,
        "messages": [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": f"{'done' if outcome == 'pass' else 'broke'} {task_id}",
            },
        ],
        "final_diff": f"+{'fixed' if outcome == 'pass' else 'regressed'}-{task_id}",
        "test_exit": 0 if outcome == "pass" else 1,
        "protocol_clean": True,
        "waste": 0.05,
        "degraded": False,
        "tainted": False,
        "permission_denied": False,
        "redaction_confirmed": True,
        "consent_withdrawn": False,
        "trimmed": False,
        "tools": [{"name": "office_execute"}],
        "file_versions": {"book.xlsx": "h1"},
        "permission_context": "rw:workdir",
        "files_read": ["book.xlsx"],
        "pair_group_id": pair_group,
    }


def _write_manifest(path, records):
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _cli_ingest(tmp_path, manifest, out_name):
    out = tmp_path / out_name
    result = runner.invoke(
        app,
        [
            "episodes",
            "ingest",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--thresholds",
            json.dumps(THRESHOLDS),
        ],
    )
    return result, out


def test_cli_ingest_exports_batch(tmp_path):
    manifest = _write_manifest(tmp_path / "episodes.jsonl", _fixture_records())
    result, out = _cli_ingest(tmp_path, manifest, "batch1")
    assert result.exit_code == 0, result.output
    assert "gates passed=True" in result.output
    assert (out / "batch_manifest.json").is_file()
    assert (out / "sft_batch.jsonl").is_file()
    assert (out / "dpo_batch.jsonl").is_file()
    manifest_data = json.loads((out / "batch_manifest.json").read_text())
    assert manifest_data["gates"]["passed"] is True
    assert manifest_data["splits"]["dpo_final"] >= 1


def test_cli_ingest_replay_hash_identical(tmp_path):
    manifest = _write_manifest(tmp_path / "episodes.jsonl", _fixture_records())
    result_a, out_a = _cli_ingest(tmp_path, manifest, "run_a")
    result_b, out_b = _cli_ingest(tmp_path, manifest, "run_b")
    assert result_a.exit_code == 0 and result_b.exit_code == 0

    def _digest(path):
        data = (path / "batch_manifest.json").read_bytes()
        return hashlib.sha256(data).hexdigest()

    assert _digest(out_a) == _digest(out_b)
    for name in ("sft_batch.jsonl", "dpo_batch.jsonl"):
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes()


def test_cli_ingest_blocked_below_thresholds(tmp_path):
    records = [_ep("e1", "t1", "g1", "p1")]
    manifest = _write_manifest(tmp_path / "episodes.jsonl", records)
    result, _ = _cli_ingest(tmp_path, manifest, "blocked")
    assert result.exit_code == 1
    assert "export blocked" in result.output


def test_cli_ingest_missing_manifest_fails(tmp_path):
    result, _ = _cli_ingest(tmp_path, tmp_path / "nope.jsonl", "x")
    assert result.exit_code == 1
    assert "not found" in result.output
