import json

from fusion_trainer.rlsl.repair_prompts import build_repair_prompts
from fusion_trainer.rlsl.reward_server import _prompt_key


def _sample(prompt):
    return {
        "prompt": prompt,
        "task_id": "xlsx-rename-sheet",
        "reward": {
            "plugin": "office_execute",
            "args": {"task_id": "xlsx-rename-sheet"},
        },
    }


def _row(prompt, *, parsed_ok, reward, completion="", detail="", seq=1):
    return {
        "seq": seq,
        "slot": 0,
        "prompt_key": _prompt_key(prompt),
        "reward": reward,
        "completion_chars": len(completion),
        "parsed_ok": parsed_ok,
        "mode": "auto",
        "ts": 0.0,
        "task_id": "xlsx-rename-sheet",
        "completion": completion,
        "error_detail": detail,
    }


def _write_capture(tmp_path, rows):
    p = tmp_path / "reward_rollouts.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(p)


def test_builds_turn2_prompt_from_failed_row(tmp_path):
    prompt = "rename the sheet"
    completion = '{"ops": [{"op": "frobnicate"}]}'
    cap = _write_capture(
        tmp_path,
        [
            _row(
                prompt,
                parsed_ok=True,
                reward=0.0,
                completion=completion,
                detail="ValueError: unknown op: 'frobnicate'",
            )
        ],
    )
    out = build_repair_prompts(cap, [_sample(prompt)])
    assert len(out) == 1
    p = out[0]["prompt"]
    assert p.startswith("rename the sheet")
    assert "Your previous attempt:" in p and completion in p
    assert "Execution error:" in p and "unknown op" in p
    assert out[0]["task_id"] == "xlsx-rename-sheet"
    assert out[0]["reward"]["plugin"] == "office_execute"


def test_skips_parse_failures_passes_and_unknown_keys(tmp_path):
    prompt = "rename the sheet"
    other = "unrelated task"
    cap = _write_capture(
        tmp_path,
        [
            _row(
                prompt,
                parsed_ok=False,
                reward=0.0,
                completion="not json",
                detail="no parsable ops in completion",
                seq=1,
            ),
            _row(
                prompt,
                parsed_ok=True,
                reward=1.0,
                completion='{"ops": []}',
                detail="",
                seq=2,
            ),
            _row(
                other, parsed_ok=True, reward=0.0, completion="x", detail="boom", seq=3
            ),
        ],
    )
    out = build_repair_prompts(cap, [_sample(prompt)])
    assert out == []


def test_dedupes_to_most_recent_failure_per_task(tmp_path):
    prompt = "rename the sheet"
    cap = _write_capture(
        tmp_path,
        [
            _row(
                prompt,
                parsed_ok=True,
                reward=0.0,
                completion="attempt one",
                detail="error one",
                seq=1,
            ),
            _row(
                prompt,
                parsed_ok=True,
                reward=0.0,
                completion="attempt two",
                detail="error two",
                seq=2,
            ),
        ],
    )
    out = build_repair_prompts(cap, [_sample(prompt)])
    assert len(out) == 1
    assert "attempt two" in out[0]["prompt"]
    assert "error two" in out[0]["prompt"]


def test_skips_pre154_capture_rows_without_detail(tmp_path):
    prompt = "rename the sheet"
    row = _row(prompt, parsed_ok=True, reward=0.0, completion="x", detail="")
    row.pop("error_detail")
    cap = _write_capture(tmp_path, [row])
    out = build_repair_prompts(cap, [_sample(prompt)])
    assert out == []
