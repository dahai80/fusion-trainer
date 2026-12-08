import json

import pytest

from fusion_trainer.dataset.flywheel_ingest import (
    FlywheelIngestError,
    build_flywheel_rollout_sink,
    find_trajectory,
    load_flywheel_traces,
    trajectory_to_rollout,
)


def _write_trace(root, trace_id, status="completed"):
    d = root / "traces"
    d.mkdir(parents=True, exist_ok=True)
    rec = {
        "trace_id": trace_id,
        "session_id": f"s-{trace_id}",
        "graph_name": "g",
        "status": status,
        "tool_names": ["probe_tool"],
        "provenance": {"has_tainted_input": False, "permission_denied_count": 0},
    }
    (d / "20261208.jsonl").open("a", encoding="utf-8").write(json.dumps(rec) + "\n")


def _write_trajectory(traj_dir, trace_id, status="completed", n_msgs=2):
    traj_dir.mkdir(parents=True, exist_ok=True)
    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "done"},
    ][:n_msgs]
    end = {
        "run_id": trace_id,
        "node_id": "g",
        "member": "",
        "ts": 0,
        "event": "end",
        "payload": {
            "messages": msgs,
            "graph_name": "g",
            "session_id": f"s-{trace_id}",
        },
        "status": status,
    }
    (traj_dir / f"1700000000000_{trace_id}.jsonl").write_text(
        json.dumps(end) + "\n", encoding="utf-8"
    )


def test_load_traces_dedupes_and_skips_bad(tmp_path):
    _write_trace(tmp_path, "t1")
    d = tmp_path / "traces"
    with (d / "20261208.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("not-json\n")
        fh.write(json.dumps({"trace_id": "t1"}) + "\n")
    recs = load_flywheel_traces(tmp_path)
    assert [r["trace_id"] for r in recs] == ["t1"]


def test_find_trajectory_matches_suffix(tmp_path):
    _write_trajectory(tmp_path, "t1")
    assert find_trajectory("t1", [tmp_path]) is not None
    assert find_trajectory("missing", [tmp_path]) is None


def test_trajectory_to_rollout_success_signal(tmp_path):
    _write_trajectory(tmp_path, "t1", status="completed")
    rec = trajectory_to_rollout(
        next(tmp_path.glob("*_t1.jsonl")), "flywheel:agent-studio"
    )
    assert rec["schema_version"] == 1
    assert rec["rollout_id"] == "t1"
    assert rec["outcome"]["signal"] == "task_success"
    assert len(rec["messages"]) == 2


def test_trajectory_to_rollout_error_signal(tmp_path):
    _write_trajectory(tmp_path, "t2", status="error")
    rec = trajectory_to_rollout(
        next(tmp_path.glob("*_t2.jsonl")), "flywheel:agent-studio"
    )
    assert rec["outcome"]["signal"] == "error"


def test_trajectory_to_rollout_no_messages_returns_none(tmp_path):
    traj_dir = tmp_path
    traj_dir.mkdir(parents=True, exist_ok=True)
    (traj_dir / "1_t3.jsonl").write_text(
        json.dumps(
            {"run_id": "t3", "event": "end", "payload": {}, "status": "completed"}
        ),
        encoding="utf-8",
    )
    assert trajectory_to_rollout(traj_dir / "1_t3.jsonl", "src") is None


def test_build_sink_end_to_end_and_empty_error(tmp_path):
    root = tmp_path / "fw" / "agent-studio"
    traj_dir = tmp_path / "traj"
    _write_trace(root, "t1")
    _write_trajectory(traj_dir, "t1")
    out = tmp_path / "sink.jsonl"
    stats = build_flywheel_rollout_sink(out, [root], [traj_dir])
    assert stats["rollouts"] == 1
    rec = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert rec["source"] == "flywheel:agent-studio"
    assert rec["messages"][0]["role"] == "user"
    with pytest.raises(FlywheelIngestError):
        build_flywheel_rollout_sink(
            tmp_path / "empty.jsonl", [root], [tmp_path / "none"]
        )


def test_trace_to_rollout_from_messages(tmp_path):
    from fusion_trainer.dataset.flywheel_ingest import trace_to_rollout

    trace = {
        "trace_id": "c1",
        "workflow_name": "demo",
        "status": "success",
        "terminal_class": "delivered_ok",
        "messages": [
            {"role": "user", "content": "organize downloads"},
            {"role": "assistant", "content": "2/2 nodes succeeded"},
        ],
    }
    rec = trace_to_rollout(trace, "flywheel:cowork")
    assert rec["schema_version"] == 1
    assert rec["rollout_id"] == "c1"
    assert rec["outcome"]["signal"] == "task_success"
    assert rec["messages"][0]["content"] == "organize downloads"


def test_trace_to_rollout_error_signal(tmp_path):
    from fusion_trainer.dataset.flywheel_ingest import trace_to_rollout

    trace = {
        "trace_id": "c2",
        "status": "failed",
        "messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "y"},
        ],
    }
    assert trace_to_rollout(trace, "flywheel:cowork")["outcome"]["signal"] == "error"
    assert trace_to_rollout({"trace_id": "c3", "status": "success"}, "s") is None


def test_build_sink_prefers_trace_messages_over_pairing(tmp_path):
    root = tmp_path / "fw" / "cowork"
    traj_dir = tmp_path / "traj"
    d = root / "traces"
    d.mkdir(parents=True, exist_ok=True)
    rec = {
        "trace_id": "c9",
        "workflow_name": "demo",
        "status": "success",
        "messages": [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "done"},
        ],
    }
    (d / "20261209.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    out = tmp_path / "sink.jsonl"
    stats = build_flywheel_rollout_sink(out, [root], [traj_dir])
    assert stats["rollouts"] == 1
    got = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert got["source"] == "flywheel:cowork"
    assert got["messages"][1]["content"] == "done"
