"""Tests for the office_rules reward plugin (office-api /v1/rewards/check)."""

import http.server
import json
import threading

import pytest

fusion_bench = pytest.importorskip(
    "fusion_bench", reason="workspace sibling, absent in CI"
)

from fusion_trainer.rlsl.office_rules import (
    office_rules_reward,
    office_rules_reward_detail,
)
from fusion_trainer.rlsl.reward_plugins import get_reward_fn

TASK_ID = "xlsx-total-formula"
RULES = [
    {"id": "excel_cell_formula_present", "args": {"cell": "B6"}},
    {"id": "excel_answer_aggregate", "args": {"cell": "B6", "op": "sum", "range": "B2:B5"}},
]
PASS_BODY = json.dumps(
    {
        "score": 1.0,
        "results": [
            {"id": "excel_cell_formula_present", "pass": True, "error_code": None},
            {"id": "excel_answer_aggregate", "pass": True, "error_code": None},
        ],
        "integrity": {"opens": True, "repairable": False},
    }
).encode()
FAIL_BODY = json.dumps(
    {
        "score": 0.0,
        "results": [
            {"id": "excel_cell_formula_present", "pass": False, "error_code": None},
            {"id": "excel_answer_aggregate", "pass": True, "error_code": None},
        ],
        "integrity": {"opens": True, "repairable": False},
    }
).encode()
CORRUPT_BODY = json.dumps(
    {
        "score": 0.0,
        "results": [],
        "integrity": {"opens": False, "repairable": True},
    }
).encode()


class _Handler(http.server.BaseHTTPRequestHandler):
    body = PASS_BODY
    seen: dict = {}

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        type(self).seen = {
            "path": self.path,
            "multipart": b"candidate.xlsx" in raw,
            "rules_field": b"excel_answer_aggregate" in raw,
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(type(self).body)

    def log_message(self, *a):
        pass


@pytest.fixture()
def scorer_server():
    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _ops_json(ops):
    return "```json\n" + json.dumps({"ops": ops}) + "\n```"


def _completion():
    return _ops_json(
        [
            {
                "op": "write_cells",
                "file": "sales.xlsx",
                "sheet": "Sales",
                "cells": {"B6": "=SUM(B2:B5)"},
            }
        ]
    )


def test_registered():
    assert get_reward_fn("office_rules") is office_rules_reward


def test_pass_scores_one(scorer_server):
    score, detail = office_rules_reward_detail(
        {"task_id": TASK_ID},
        _completion(),
        {"task_id": TASK_ID, "endpoint": scorer_server, "rules": RULES},
    )
    assert score == 1.0
    assert detail == ""
    assert _Handler.seen["multipart"] and _Handler.seen["rules_field"]


def test_fail_returns_zero_with_blame(scorer_server):
    _Handler.body = FAIL_BODY
    try:
        score, detail = office_rules_reward_detail(
            {"task_id": TASK_ID},
            _completion(),
            {"task_id": TASK_ID, "endpoint": scorer_server, "rules": RULES},
        )
    finally:
        _Handler.body = PASS_BODY
    assert score == 0.0
    assert "excel_cell_formula_present" in detail


def test_corrupt_candidate_is_zero(scorer_server):
    _Handler.body = CORRUPT_BODY
    try:
        score, detail = office_rules_reward_detail(
            {"task_id": TASK_ID},
            _completion(),
            {"task_id": TASK_ID, "endpoint": scorer_server, "rules": RULES},
        )
    finally:
        _Handler.body = PASS_BODY
    assert score == 0.0
    assert "integrity" in detail


def test_no_rules_is_loud_zero():
    score, detail = office_rules_reward_detail(
        {"task_id": TASK_ID}, _completion(), {"task_id": TASK_ID}
    )
    assert score == 0.0
    assert "no rules" in detail


def test_no_ops_is_zero(scorer_server):
    score, detail = office_rules_reward_detail(
        {"task_id": TASK_ID},
        "prose only, no json",
        {"task_id": TASK_ID, "endpoint": scorer_server, "rules": RULES},
    )
    assert score == 0.0
    assert "no parsable ops" in detail


def test_endpoint_down_is_zero_not_raise():
    score, detail = office_rules_reward_detail(
        {"task_id": TASK_ID},
        _completion(),
        {"task_id": TASK_ID, "endpoint": "http://127.0.0.1:1", "rules": RULES},
    )
    assert score == 0.0
    assert detail
