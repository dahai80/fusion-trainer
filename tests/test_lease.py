import sys
import threading
import time
import types

import pytest

from fusion_trainer.lease import (
    DIRECTIVE_PREEMPT,
    DIRECTIVE_RUN,
    DIRECTIVE_SOFT_PAUSE,
    DIRECTIVE_THROTTLE,
    GB,
    LeaseDenied,
    LeaseDirective,
    LeaseError,
    MemoryLeaseGuard,
)


class FakeMX:
    def __init__(self):
        self.calls = []
        self.active = 3.5 * GB
        self.peak = 6.0 * GB
        self.metal = types.SimpleNamespace(
            set_memory_limit=lambda b: self.calls.append(("set_memory_limit", b)),
            set_cache_limit=lambda b: self.calls.append(("set_cache_limit", b)),
            get_active_memory=lambda: self.active,
            get_peak_memory=lambda: self.peak,
        )

    def clear_cache(self):
        self.calls.append(("clear_cache", None))


@pytest.fixture
def fake_mx(monkeypatch):
    mx = FakeMX()
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    return mx


def make_guard(**kw):
    defaults = dict(
        mlx_url="http://127.0.0.1:11434",
        job_id="job-1",
        requested_gb=12.0,
        min_gb=8.0,
    )
    defaults.update(kw)
    return MemoryLeaseGuard(**defaults)


def patch_request(guard, handler):
    guard._request = handler


def test_acquire_success_sets_metal_limit(fake_mx):
    g = make_guard()

    def handler(method, path, payload=None):
        if method == "DELETE":
            return {}
        assert method == "POST"
        assert path == "/admin/api/memory/lease/acquire"
        assert payload["job_id"] == "job-1"
        assert payload["pid"] > 0
        return {"lease_id": "l-1", "granted_gb": 8.0}

    patch_request(g, handler)
    with g as entered:
        assert entered is g
        assert g.lease_id == "l-1"
        assert g.granted_gb == 8.0
        assert ("set_memory_limit", 8 * GB) in fake_mx.calls
        assert ("set_cache_limit", int(8 * GB * 0.25)) in fake_mx.calls


def test_acquire_denied_503_raises(fake_mx):
    g = make_guard()

    def handler(method, path, payload=None):
        raise LeaseDenied("503 queued")

    patch_request(g, handler)
    with pytest.raises(LeaseDenied):
        g.__enter__()


def test_step_gate_throttle_sleeps(fake_mx, monkeypatch):
    g = make_guard()
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    patch_request(
        g,
        lambda m, p, payload=None: {
            "directive": DIRECTIVE_THROTTLE,
            "throttle_ms": 200,
        },
    )
    g.lease_id = "l-1"
    g._directive = LeaseDirective(DIRECTIVE_THROTTLE, 200)
    g.step_gate(1, on_preempt=lambda: None)
    assert 0.2 in sleeps


def test_step_gate_soft_pause_until_run(fake_mx, monkeypatch):
    g = make_guard()
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    responses = iter(
        [
            {"directive": DIRECTIVE_SOFT_PAUSE},
            {"directive": DIRECTIVE_SOFT_PAUSE},
            {"directive": DIRECTIVE_RUN},
        ]
    )
    heartbeats = []

    def handler(method, path, payload=None):
        heartbeats.append((method, path, payload))
        return next(responses)

    patch_request(g, handler)
    g.lease_id = "l-1"
    g._directive = LeaseDirective(DIRECTIVE_SOFT_PAUSE, 0)
    g.step_gate(7, on_preempt=lambda: None)
    assert len(heartbeats) == 3
    assert heartbeats[0][1] == "/admin/api/memory/lease/l-1/heartbeat"
    assert heartbeats[0][2]["step"] == 7
    assert len(sleeps) >= 2


def test_step_gate_preempt_checkpoints_and_exits(fake_mx, monkeypatch):
    g = make_guard()
    monkeypatch.setattr(time, "sleep", lambda s: None)
    patch_request(
        g, lambda m, p, payload=None: {"directive": DIRECTIVE_PREEMPT, "throttle_ms": 0}
    )
    g.lease_id = "l-1"
    g._last_hb = 0.0
    checkpointed = []
    with pytest.raises(SystemExit):
        g.step_gate(9, on_preempt=lambda: checkpointed.append(9))
    assert checkpointed == [9]


def test_step_gate_run_is_noop(fake_mx, monkeypatch):
    g = make_guard()
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    patch_request(g, lambda m, p, payload=None: {"directive": DIRECTIVE_RUN})
    g.lease_id = "l-1"
    g.step_gate(1, on_preempt=lambda: None)
    assert sleeps == []


def test_heartbeat_failure_keeps_directive(fake_mx, monkeypatch):
    g = make_guard()
    monkeypatch.setattr(time, "sleep", lambda s: None)
    calls = {"n": 0}

    def handler(method, path, payload=None):
        calls["n"] += 1
        if "heartbeat" in path:
            raise LeaseError("boom")
        return {"lease_id": "l-1", "granted_gb": 8.0}

    patch_request(g, handler)
    g.lease_id = "l-1"
    g.step_gate(2, on_preempt=lambda: None)
    assert g._directive.action == DIRECTIVE_RUN
    assert calls["n"] == 1


def test_release_sends_delete(fake_mx):
    g = make_guard()
    seen = []

    def handler(method, path, payload=None):
        seen.append((method, path))
        if method == "DELETE":
            return {}
        return {"lease_id": "l-1", "granted_gb": 8.0}

    patch_request(g, handler)
    with g:
        pass
    g.release()
    assert seen[-1] == ("DELETE", "/admin/api/memory/lease/l-1")
    g.release()
    assert sum(1 for m, _ in seen if m == "DELETE") == 1


def test_exit_releases_lease(fake_mx):
    g = make_guard()
    seen = []

    def handler(method, path, payload=None):
        seen.append(method)
        if method == "DELETE":
            return {}
        return {"lease_id": "l-1", "granted_gb": 8.0}

    patch_request(g, handler)
    with g:
        assert g.lease_id == "l-1"
    assert g.lease_id is None
    assert seen[-1] == "DELETE"


def test_metal_unavailable_degrades(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    g = make_guard()
    assert g._load_mx() is None
    g.granted_gb = 8.0
    g._enforce_metal_limit()
    assert g._memory_stats_gb() == (0.0, 0.0)


def test_acquire_unreachable_raises_lease_error(monkeypatch):
    import urllib.error

    g = make_guard()

    def fake_urlopen(req, timeout=None):
        raise urllib.error.URLError("conn refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(LeaseError):
        g._request("POST", "/admin/api/memory/lease/acquire", {"job_id": "j"})


def test_directive_defaults():
    d = LeaseDirective(DIRECTIVE_THROTTLE, 250)
    assert d.action == DIRECTIVE_THROTTLE
    assert d.throttle_ms == 250
    assert LeaseDirective(DIRECTIVE_RUN).throttle_ms == 0


def test_concurrent_release_only_once(fake_mx):
    g = make_guard()
    g.lease_id = "l-x"
    deletes = []
    lock = threading.Lock()

    def handler(method, path, payload=None):
        with lock:
            deletes.append(method)
        return {}

    patch_request(g, handler)
    threads = [threading.Thread(target=g.release) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert deletes.count("DELETE") == 1


def test_headers_carry_admin_route():
    g = make_guard()
    headers = g._headers()
    assert headers["X-Fusion-Route"] == "admin"
    assert headers["Content-Type"] == "application/json"
