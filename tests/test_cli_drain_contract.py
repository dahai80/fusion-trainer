# fusion-cli #168 contract: memory lease config knob + SIGTERM drain.
# AC-power gating is CLI-owned (single source of truth) — nothing to test
# trainer-side beyond the documented no-op.

import os
import signal

from fusion_trainer.lease import apply_config_lease


class TestApplyConfigLease:
    def test_zero_is_noop(self, monkeypatch):
        monkeypatch.delenv("FUSION_TRAINER_LEASE_GB", raising=False)
        apply_config_lease(0.0)
        assert "FUSION_TRAINER_LEASE_GB" not in os.environ

    def test_applies_when_env_unset(self, monkeypatch):
        monkeypatch.delenv("FUSION_TRAINER_LEASE_GB", raising=False)
        apply_config_lease(24.0)
        assert os.environ["FUSION_TRAINER_LEASE_GB"] == "24.0"

    def test_env_override_wins(self, monkeypatch):
        monkeypatch.setenv("FUSION_TRAINER_LEASE_GB", "12")
        apply_config_lease(24.0)
        assert os.environ["FUSION_TRAINER_LEASE_GB"] == "12"


class TestTrainerConfigLeaseField:
    def test_default_zero(self):
        from fusion_trainer.config import TrainerConfig

        assert TrainerConfig().max_lease_gb == 0.0

    def test_explicit_value(self):
        from fusion_trainer.config import TrainerConfig

        assert TrainerConfig(max_lease_gb=32.0).max_lease_gb == 32.0


class TestSigtermDrain:
    def _make_manager(self, statuses_over_time):
        # statuses_over_time: list of lists — each list() call advances one
        # poll step of the drain loop.
        from unittest.mock import MagicMock

        mgr = MagicMock()
        snapshots = [list(s) for s in statuses_over_time]
        calls = {"n": 0}

        def list_runs(limit=50):
            idx = min(calls["n"], len(snapshots) - 1)
            calls["n"] += 1
            return snapshots[idx]

        mgr.list_runs = list_runs
        mgr.stop_run = MagicMock()
        return mgr, calls

    def test_drain_cancels_active_runs_and_exits(self, monkeypatch):
        import bridge.server as bs

        runs = [
            {"run_id": "r1", "status": "running"},
            {"run_id": "r2", "status": "completed"},
        ]
        mgr, _ = self._make_manager([runs, [{"run_id": "r1", "status": "cancelled"}]])
        monkeypatch.setattr(bs, "_rm", lambda: mgr)
        exits = []
        monkeypatch.setattr(os, "_exit", lambda code: exits.append(code))
        sleeps = []
        monkeypatch.setattr(bs.time, "sleep", lambda s: sleeps.append(s))
        monkeypatch.setattr(bs.time, "monotonic", lambda: 0.0)
        monkeypatch.setenv("FUSION_TRAINER_DRAIN_TIMEOUT_S", "5")
        bs.DRAIN_TIMEOUT_S = 5.0
        handler = None
        installed = {}
        monkeypatch.setattr(
            signal, "signal", lambda sig, h: installed.__setitem__(sig, h)
        )
        bs._install_sigterm_drain()
        handler = installed[signal.SIGTERM]
        handler(signal.SIGTERM, None)
        mgr.stop_run.assert_called_once_with("r1")
        assert exits == [0]

    def test_drain_timeout_bounds_exit(self, monkeypatch):
        import bridge.server as bs

        runs = [{"run_id": "r1", "status": "running"}]
        mgr, _ = self._make_manager([runs, runs, runs, runs])
        monkeypatch.setattr(bs, "_rm", lambda: mgr)
        exits = []
        monkeypatch.setattr(os, "_exit", lambda code: exits.append(code))
        # 1st call sets deadline=0+5; 2nd call (loop check) already past it —
        # the drain loop must exit on the first pass when the wall clock has
        # consumed the whole drain budget.
        clock = iter([0.0, 1e12, 1e12, 1e12])
        monkeypatch.setattr(bs.time, "monotonic", lambda: next(clock, 1e12))
        monkeypatch.setattr(bs.time, "sleep", lambda s: None)
        monkeypatch.setenv("FUSION_TRAINER_DRAIN_TIMEOUT_S", "5")
        bs.DRAIN_TIMEOUT_S = 5.0
        installed = {}
        monkeypatch.setattr(
            signal, "signal", lambda sig, h: installed.__setitem__(sig, h)
        )
        bs._install_sigterm_drain()
        installed[signal.SIGTERM](signal.SIGTERM, None)
        mgr.stop_run.assert_called_once_with("r1")
        assert exits == [0]

    def test_drain_default_timeout_60s(self, monkeypatch):
        monkeypatch.delenv("FUSION_TRAINER_DRAIN_TIMEOUT_S", raising=False)
        import importlib

        import bridge.server as bs

        importlib.reload(bs)
        assert bs.DRAIN_TIMEOUT_S == 60.0
        monkeypatch.setenv("FUSION_TRAINER_DRAIN_TIMEOUT_S", "30")
        importlib.reload(bs)
        assert bs.DRAIN_TIMEOUT_S == 30.0
