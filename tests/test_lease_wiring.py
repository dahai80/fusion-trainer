import pytest

import fusion_trainer.mlx_client as mxc
from fusion_trainer.lease import (
    DIRECTIVE_PREEMPT,
    DIRECTIVE_RUN,
    DIRECTIVE_THROTTLE,
    LeasePreemptedError,
    MemoryLeaseGuard,
    acquire_job_lease,
    lease_enabled,
)
from fusion_trainer.mlx_client import MLXFineTuneClient


class _Resp:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200

    def json(self):
        return self._payload

    @property
    def text(self):
        return ""


def _fake_lease_request(self, method, path, payload=None):
    if method == "DELETE":
        return {}
    return {"lease_id": "l-1", "granted_gb": 8.0, "directive": "RUN"}


def make_client(job_payloads):
    client = MLXFineTuneClient(port=11434, admin_token="tok")
    calls = []

    class _FakeHttp:
        def request(self, method, url, json=None, params=None, timeout=None):
            calls.append((method, url))
            if "/cancel" in url:
                return _Resp({})
            return _Resp(
                job_payloads.pop(0) if len(job_payloads) > 1 else job_payloads[0]
            )

        def close(self):
            pass

    client._http = _FakeHttp()
    return client, calls


class StubGuard:
    def __init__(self, actions):
        self.actions = list(actions)
        self.heartbeats = []
        self.released = False

    def poll_gate(self, step, on_preempt):
        action = self.actions.pop(0) if self.actions else DIRECTIVE_RUN
        self.heartbeats.append((step, action))
        if action == DIRECTIVE_PREEMPT:
            on_preempt()
            raise LeasePreemptedError("preempted")

    def release(self):
        self.released = True


def test_lease_disabled_by_default(monkeypatch):
    monkeypatch.delenv("FUSION_TRAINER_MEMORY_LEASE", raising=False)
    assert lease_enabled() is False
    assert acquire_job_lease("job-1", "http://127.0.0.1:11434") is None


def test_lease_enabled_returns_guard(monkeypatch):
    monkeypatch.setenv("FUSION_TRAINER_MEMORY_LEASE", "1")
    monkeypatch.setattr(MemoryLeaseGuard, "_request", _fake_lease_request)
    guard = acquire_job_lease("job-1", "http://127.0.0.1:11434")
    assert guard is not None
    guard.release()


def test_lease_acquire_failure_returns_none(monkeypatch):
    monkeypatch.setenv("FUSION_TRAINER_MEMORY_LEASE", "1")

    def failing(self, method, path, payload=None):
        from fusion_trainer.lease import LeaseDeniedError

        raise LeaseDeniedError("503")

    monkeypatch.setattr(MemoryLeaseGuard, "_request", failing)
    assert acquire_job_lease("job-1", "http://127.0.0.1:11434") is None


def test_wait_for_job_preempt_cancels_and_releases(monkeypatch):
    monkeypatch.setattr(
        mxc, "acquire_job_lease", lambda job_id, base: StubGuard([DIRECTIVE_PREEMPT])
    )
    client, calls = make_client([{"status": "running", "step": 1}] * 5)
    with pytest.raises(LeasePreemptedError):
        client.wait_for_job("job-1", poll_interval=0.01, timeout=5.0)
    assert any(m == "POST" and u.endswith("/jobs/job-1/cancel") for m, u in calls)


def test_wait_for_job_release_on_complete(monkeypatch):
    stub = StubGuard([DIRECTIVE_RUN])
    monkeypatch.setattr(mxc, "acquire_job_lease", lambda job_id, base: stub)
    client, calls = make_client([{"status": "completed", "step": 3}])
    job = client.wait_for_job("job-1", poll_interval=0.01, timeout=5.0)
    assert job["status"] == "completed"
    assert stub.released is True


def test_wait_for_job_no_lease_when_disabled(monkeypatch):
    monkeypatch.setattr(mxc, "acquire_job_lease", lambda job_id, base: None)
    client, calls = make_client([{"status": "completed", "step": 1}])
    job = client.wait_for_job("job-1", poll_interval=0.01, timeout=5.0)
    assert job["status"] == "completed"
    assert not any("/cancel" in u for _, u in calls)


def test_poll_gate_real_guard_throttle(monkeypatch):
    import time as time_mod

    guard = MemoryLeaseGuard(
        mlx_url="http://127.0.0.1:11434", job_id="j", requested_gb=8, min_gb=4
    )
    guard.lease_id = "l-1"
    guard._request = lambda m, p, payload=None: {
        "directive": DIRECTIVE_THROTTLE,
        "throttle_ms": 120,
    }
    sleeps = []
    monkeypatch.setattr(time_mod, "sleep", lambda s: sleeps.append(s))
    guard.poll_gate(1, on_preempt=lambda: None)
    assert 0.12 in sleeps


def test_poll_gate_heartbeat_throttled(monkeypatch):
    import time as time_mod

    guard = MemoryLeaseGuard(
        mlx_url="http://127.0.0.1:11434", job_id="j", requested_gb=8, min_gb=4
    )
    guard.lease_id = "l-1"
    n = {"hb": 0}

    def handler(m, p, payload=None):
        n["hb"] += 1
        return {"directive": DIRECTIVE_RUN}

    guard._request = handler
    monkeypatch.setattr(time_mod, "sleep", lambda s: None)
    guard.poll_gate(1, on_preempt=lambda: None)
    guard.poll_gate(2, on_preempt=lambda: None)
    assert n["hb"] == 1
