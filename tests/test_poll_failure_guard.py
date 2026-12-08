# Bounded consecutive poll-failure abort for wait_for_* loops — an engine
# that stays unreachable must fail the wait instead of zombie-polling to
# the 24h deadline (observed live: engine killed mid-GRPO, trainer logged
# 502s forever).

import pytest

from fusion_trainer.mlx_client import (
    MLXFineTuneClient,
    MLXFineTuneError,
    _poll_failure_limit,
    _PollFailureGuard,
)


class TestPollFailureLimit:
    def test_default(self, monkeypatch):
        monkeypatch.delenv(
            "FUSION_TRAINER_POLL_MAX_CONSECUTIVE_FAILURES", raising=False
        )
        assert _poll_failure_limit() == 150

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("FUSION_TRAINER_POLL_MAX_CONSECUTIVE_FAILURES", "5")
        assert _poll_failure_limit() == 5

    def test_invalid_env_falls_back(self, monkeypatch):
        monkeypatch.setenv("FUSION_TRAINER_POLL_MAX_CONSECUTIVE_FAILURES", "abc")
        assert _poll_failure_limit() == 150

    def test_nonpositive_env_falls_back(self, monkeypatch):
        monkeypatch.setenv("FUSION_TRAINER_POLL_MAX_CONSECUTIVE_FAILURES", "0")
        assert _poll_failure_limit() == 150


class TestPollFailureGuard:
    def test_resets_on_success(self):
        guard = _PollFailureGuard("wait_for_test")
        guard.note_failure(Exception("boom"))
        guard.note_failure(Exception("boom"))
        guard.note_success()
        guard.note_failure(Exception("boom"))
        assert guard.count == 1

    def test_raises_at_limit(self, monkeypatch):
        monkeypatch.setenv("FUSION_TRAINER_POLL_MAX_CONSECUTIVE_FAILURES", "3")
        guard = _PollFailureGuard("wait_for_test")
        with pytest.raises(MLXFineTuneError, match="consecutive poll failures"):
            for _ in range(3):
                guard.note_failure(Exception("down"))

    def test_transient_below_limit_does_not_raise(self):
        guard = _PollFailureGuard("wait_for_test")
        guard.note_failure(Exception("down"))
        assert guard.count == 1


class TestWaitLoopAbort:
    def test_wait_for_job_aborts_on_dead_engine(self, monkeypatch):
        monkeypatch.setenv("FUSION_TRAINER_POLL_MAX_CONSECUTIVE_FAILURES", "3")
        client = MLXFineTuneClient(base_url="http://localhost", port=1)

        def always_down(job_id):
            raise MLXFineTuneError("502 bad gateway", status_code=502)

        monkeypatch.setattr(client, "get_job", always_down)
        with pytest.raises(MLXFineTuneError, match="engine unreachable"):
            client.wait_for_job("deadjob", poll_interval=0.01, timeout=5.0)

    def test_wait_for_grpo_job_aborts_on_dead_engine(self, monkeypatch):
        monkeypatch.setenv("FUSION_TRAINER_POLL_MAX_CONSECUTIVE_FAILURES", "3")
        client = MLXFineTuneClient(base_url="http://localhost", port=1)

        def always_down(job_id):
            raise MLXFineTuneError("502 bad gateway", status_code=502)

        monkeypatch.setattr(client, "get_grpo_job", always_down)
        with pytest.raises(MLXFineTuneError, match="engine unreachable"):
            client.wait_for_grpo_job("deadjob", poll_interval=0.01, timeout=5.0)

    def test_wait_for_job_survives_transient_failures(self, monkeypatch):
        monkeypatch.setenv("FUSION_TRAINER_POLL_MAX_CONSECUTIVE_FAILURES", "10")
        client = MLXFineTuneClient(base_url="http://localhost", port=1)
        calls = {"n": 0}

        def flaky(job_id):
            calls["n"] += 1
            if calls["n"] <= 5:
                raise MLXFineTuneError("502 bad gateway", status_code=502)
            return {"status": "completed"}

        monkeypatch.setattr(client, "get_job", flaky)
        job = client.wait_for_job("flakyjob", poll_interval=0.01, timeout=5.0)
        assert job["status"] == "completed"
