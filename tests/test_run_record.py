"""Durable run record tests (#196).

Covers: launch/progress/terminal persistence, reload, adapter evidence
verification, engine reconciliation of stale running markers, fail-closed
success predicate, and SFT-trainer integration on every terminal path
(success, engine failure, process interruption, incomplete adapter).
"""

import json

from fusion_trainer.run_record import (
    RunRecord,
    is_success,
    load_run_record,
    reconcile_with_engine,
    verify_adapter_evidence,
)


class TestRunRecordUnit:
    def test_launch_and_terminal_persisted(self, tmp_path):
        rec = RunRecord(tmp_path)
        rec.start(model="m", job_id="j1", adapter_name="a")
        rec.progress(step=5, job_id="j1", engine={"status": "running", "step": 5})
        rec.terminal("completed", job_id="j1")
        data = json.loads((tmp_path / "run_record.json").read_text())
        assert data["status"] == "completed"
        assert data["model"] == "m"
        assert data["engine_job_id"] == "j1"
        assert data["launched_at"].endswith("Z")
        assert data["finished_at"].endswith("Z")
        kinds = [e["kind"] for e in data["events"]]
        assert "launch" in kinds and "progress" in kinds and "terminal" in kinds

    def test_reload_survives_restart(self, tmp_path):
        rec = RunRecord(tmp_path)
        rec.start(model="m", job_id="j2", adapter_name="a")
        rec.progress(step=3, job_id="j2")
        rec2 = RunRecord(tmp_path)
        assert rec2.data["status"] == "running"
        assert rec2.data["engine_job_id"] == "j2"
        assert rec2.data["step"] == 3
        rec2.terminal("failed", job_id="j2", error="boom")
        rec3 = RunRecord(tmp_path)
        assert rec3.data["status"] == "failed"
        assert rec3.data["error"] == "boom"

    def test_corrupt_record_recovers(self, tmp_path):
        (tmp_path / "run_record.json").write_text("{not json")
        rec = RunRecord(tmp_path)
        assert rec.data["events"] == []
        rec.start(model="m", job_id="j3")
        rec.terminal("failed", job_id="j3", error="x")
        assert load_run_record(tmp_path)["status"] == "failed"

    def test_load_missing_returns_none(self, tmp_path):
        assert load_run_record(tmp_path) is None

    def test_engine_response_preserved_on_terminal(self, tmp_path):
        rec = RunRecord(tmp_path)
        rec.start(model="m", job_id="j4")
        rec.terminal(
            "interrupted",
            job_id="j4",
            error="cancelled engine-side",
            engine_response={
                "job_id": "j4",
                "status": "cancelled",
                "error": "restart recovery",
            },
        )
        data = load_run_record(tmp_path)
        assert data["engine_response"]["status"] == "cancelled"
        assert data["engine_response"]["error"] == "restart recovery"


class TestAdapterEvidence:
    def test_weights_present_ok(self, tmp_path):
        (tmp_path / "adapters.safetensors").write_bytes(b"w")
        ev = verify_adapter_evidence(tmp_path)
        assert ev["ok"] is True

    def test_config_only_incomplete(self, tmp_path):
        (tmp_path / "adapter_config.json").write_text("{}")
        ev = verify_adapter_evidence(tmp_path)
        assert ev["ok"] is False
        assert "adapters.safetensors" in ev["missing"]

    def test_empty_weights_incomplete(self, tmp_path):
        (tmp_path / "adapters.safetensors").write_bytes(b"")
        ev = verify_adapter_evidence(tmp_path)
        assert ev["ok"] is False
        assert "adapters.safetensors" in ev["empty_files"]


class TestReconcile:
    def test_stale_running_with_missing_engine_job_becomes_interrupted(self, tmp_path):
        rec = RunRecord(tmp_path)
        rec.start(model="m", job_id="ghost")
        out = reconcile_with_engine(rec, None, engine_error="404 not found")
        assert out["status"] == "interrupted"
        assert "404" in out["error"]

    def test_stale_running_with_engine_terminal_adopts_engine_status(self, tmp_path):
        rec = RunRecord(tmp_path)
        rec.start(model="m", job_id="j5")
        out = reconcile_with_engine(
            rec, {"job_id": "j5", "status": "failed", "error": "oom"}
        )
        assert out["status"] == "failed"
        assert out["error"] == "oom"

    def test_stale_running_engine_still_running_updates_last_seen(self, tmp_path):
        rec = RunRecord(tmp_path)
        rec.start(model="m", job_id="j6")
        out = reconcile_with_engine(rec, {"job_id": "j6", "status": "running"})
        assert out["status"] == "running"
        assert out["last_seen_engine_status"] == "running"

    def test_terminal_record_untouched(self, tmp_path):
        rec = RunRecord(tmp_path)
        rec.start(model="m", job_id="j7")
        rec.terminal("completed", job_id="j7")
        out = reconcile_with_engine(rec, None)
        assert out["status"] == "completed"


class TestSuccessPredicate:
    def test_completed_without_evidence_not_success(self):
        assert is_success({"status": "completed"}) is False

    def test_completed_with_bad_evidence_not_success(self):
        assert (
            is_success({"status": "completed", "adapter_evidence": {"ok": False}})
            is False
        )

    def test_completed_with_verified_evidence_is_success(self):
        assert (
            is_success({"status": "completed", "adapter_evidence": {"ok": True}})
            is True
        )

    def test_non_terminal_not_success(self):
        assert is_success({"status": "running"}) is False


class TestSFTIntegration:
    def _trainer(self, tmp_path):
        from fusion_trainer.config import TrainerConfig
        from fusion_trainer.sft.trainer import SFTTrainer

        cfg = TrainerConfig()
        cfg.sft.model = "m-test"
        cfg.sft.run_name = "rr-test"
        cfg.sft.output_dir = str(tmp_path)
        return SFTTrainer(cfg)

    def _run(self, trainer, monkeypatch, tmp_path, **fake_kw):
        from tests.test_sft_trainer import _patch_mlx_client

        _patch_mlx_client(monkeypatch, tmp_path=tmp_path, **fake_kw)
        return trainer._run_training([{"text": "hello"}], [])

    def test_success_writes_verified_record(self, tmp_path, monkeypatch):
        trainer = self._trainer(tmp_path)
        result = self._run(trainer, monkeypatch, tmp_path)
        assert result["status"] == "completed"
        rec = load_run_record(tmp_path)
        assert rec["status"] == "completed"
        assert rec["adapter_evidence"]["ok"] is True
        assert is_success(rec) is True

    def test_engine_failure_terminal(self, tmp_path, monkeypatch):
        trainer = self._trainer(tmp_path)
        result = self._run(trainer, monkeypatch, tmp_path, final_status="failed")
        assert result["status"] == "failed"
        rec = load_run_record(tmp_path)
        assert rec["status"] == "failed"
        assert is_success(rec) is False

    def test_engine_cancelled_maps_to_interrupted(self, tmp_path, monkeypatch):
        trainer = self._trainer(tmp_path)
        result = self._run(trainer, monkeypatch, tmp_path, final_status="cancelled")
        assert result["status"] == "interrupted"
        rec = load_run_record(tmp_path)
        assert rec["status"] == "interrupted"
        assert rec["engine_response"]["status"] == "cancelled"

    def test_completed_with_missing_weights_fails_closed(self, tmp_path, monkeypatch):
        trainer = self._trainer(tmp_path)
        result = self._run(
            trainer,
            monkeypatch,
            tmp_path,
            adapter_path=str(tmp_path / "nowhere"),
        )
        assert result["status"] == "incomplete"
        rec = load_run_record(tmp_path)
        assert rec["status"] == "incomplete"
        assert rec["adapter_evidence"]["ok"] is False
        assert is_success(rec) is False

    def test_user_cancel_marks_cancelled(self, tmp_path, monkeypatch):
        from fusion_trainer.mlx_client import MLXFineTuneError
        from tests.test_sft_trainer import _patch_mlx_client

        trainer = self._trainer(tmp_path)
        trainer.is_canceled = lambda: True
        _patch_mlx_client(monkeypatch, tmp_path=tmp_path)

        import fusion_trainer.mlx_client as mlx_mod

        class _CancelClient(mlx_mod.MLXFineTuneClient):
            def __init__(self, *a, **kw):
                pass

            def close(self):
                pass

            def create_job(self, **kw):
                return {"job_id": "cancel-me", "status": "queued"}

            def wait_for_job(self, job_id, **kw):
                raise MLXFineTuneError(f"job {job_id} cancelled by user")

        monkeypatch.setattr(mlx_mod, "MLXFineTuneClient", _CancelClient)
        result = trainer._run_training([{"text": "hello"}], [])
        assert result["status"] == "cancelled"
        rec = load_run_record(tmp_path)
        assert rec["status"] == "cancelled"
        assert "cancelled by user" in rec["error"]

    def test_engine_restart_404_marks_interrupted(self, tmp_path, monkeypatch):
        from fusion_trainer.mlx_client import MLXFineTuneError
        from tests.test_sft_trainer import _patch_mlx_client

        trainer = self._trainer(tmp_path)
        _patch_mlx_client(monkeypatch, tmp_path=tmp_path)
        import fusion_trainer.mlx_client as mlx_mod

        class _LostClient(mlx_mod.MLXFineTuneClient):
            def __init__(self, *a, **kw):
                pass

            def close(self):
                pass

            def create_job(self, **kw):
                return {"job_id": "lost-job", "status": "queued"}

            def wait_for_job(self, job_id, **kw):
                raise MLXFineTuneError(f"job {job_id} not found", status_code=404)

        monkeypatch.setattr(mlx_mod, "MLXFineTuneClient", _LostClient)
        result = trainer._run_training([{"text": "hello"}], [])
        assert result["status"] == "interrupted"
        rec = load_run_record(tmp_path)
        assert rec["status"] == "interrupted"
        assert rec["engine_job_id"] == "lost-job"

    def test_unexpected_exception_no_phantom_running(self, tmp_path, monkeypatch):
        from tests.test_sft_trainer import _patch_mlx_client

        trainer = self._trainer(tmp_path)
        _patch_mlx_client(monkeypatch, tmp_path=tmp_path)
        import fusion_trainer.mlx_client as mlx_mod

        class _CrashClient(mlx_mod.MLXFineTuneClient):
            def __init__(self, *a, **kw):
                pass

            def close(self):
                pass

            def create_job(self, **kw):
                return {"job_id": "crash-job", "status": "queued"}

            def wait_for_job(self, job_id, **kw):
                raise OSError("disk on fire")

        monkeypatch.setattr(mlx_mod, "MLXFineTuneClient", _CrashClient)
        import contextlib

        with contextlib.suppress(OSError):
            trainer._run_training([{"text": "hello"}], [])
        rec = load_run_record(tmp_path)
        assert rec is not None
        assert rec["status"] == "failed"
        assert "without terminal status" in rec["error"]
