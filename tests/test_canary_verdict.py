# fusion-eval#95: verdict-driven canary consumer. Real HTTP fake gateway proves
# the nightly controller promotes or rolls back only the registered pair.
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fusion_trainer.canary import apply_canary_verdict


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        self.server.calls.append(
            (self.command, self.path, body, self.headers.get("Authorization"))
        )
        response = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def do_DELETE(self):
        self.server.calls.append(
            (self.command, self.path, {}, self.headers.get("Authorization"))
        )
        response = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, *_args):
        return


@pytest.fixture
def gateway():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.calls = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_register_includes_model_then_promote(gateway):
    server, base = gateway
    out = apply_canary_verdict(base, "qwen3.5-4b", "adapter-v2", "promote")
    assert out["registered"] is True
    assert out["action"] == "promoted"
    assert server.calls[0][:3] == (
        "POST",
        "/admin/api/canary/register",
        {
            "model": "qwen3.5-4b",
            "adapter": "adapter-v2",
            "traffic_share": 0.1,
            "sticky": True,
        },
    )
    assert server.calls[1][:3] == (
        "POST",
        "/admin/api/canary/promote",
        {"model": "qwen3.5-4b", "adapter": "adapter-v2"},
    )


def test_rollback_deletes_same_adapter(gateway):
    server, base = gateway
    out = apply_canary_verdict(base, "qwen3.5-4b", "adapter-v2", "rollback")
    assert out["action"] == "rolled_back"
    assert server.calls[-1][:3] == ("DELETE", "/admin/api/canary/adapter-v2", {})


def test_hold_does_not_mutate_routing(gateway):
    server, base = gateway
    out = apply_canary_verdict(base, "qwen3.5-4b", "adapter-v2", "hold")
    assert out["action"] == "hold"
    assert [call[1] for call in server.calls] == ["/admin/api/canary/register"]


def test_unknown_verdict_does_not_register(gateway):
    server, base = gateway
    out = apply_canary_verdict(base, "qwen3.5-4b", "adapter-v2", "unknown")
    assert out["action"] == "hold"
    assert server.calls == []


def test_registration_failure_is_fail_visible_without_promote(gateway):
    server, base = gateway
    original = _Handler.do_POST

    def reject(self):
        self.send_response(401)
        self.send_header("Content-Length", "0")
        self.end_headers()

    _Handler.do_POST = reject
    try:
        out = apply_canary_verdict(base, "qwen3.5-4b", "adapter-v2", "promote")
    finally:
        _Handler.do_POST = original
    assert out["registered"] is False
    assert out["action"] == "unregistered"
    assert len(server.calls) == 0
