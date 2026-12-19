"""Tests for RLSL engines — reward, dpo, orpo trainers and pipeline.

Targets: rlsl/reward.py, rlsl/dpo.py, rlsl/orpo.py, rlsl/pipeline.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from fusion_trainer.config import DatasetConfig, RLSLConfig, SFTConfig, TrainerConfig
from fusion_trainer.rlsl import (
    DPOTrainer,
    ORPOTrainer,
    RewardTrainer,
    RLSLEngine,
    RLSLUnsupportedError,
)


def _make_preference_data(n: int = 5) -> list[dict]:
    return [
        {"prompt": f"Q{i}", "chosen": f"Good answer {i}", "rejected": f"Bad answer {i}"}
        for i in range(n)
    ]


def _make_config(method: str = "dpo", **kwargs) -> TrainerConfig:
    return TrainerConfig(
        dataset=DatasetConfig(path="/tmp/test.jsonl"),
        sft=SFTConfig(model="test-model"),
        rlsl=RLSLConfig(method=method, **kwargs),
        cache_path="/tmp",
    )


def _patch_pref_client(monkeypatch, final_status="completed"):
    # Patch MLXFineTuneClient so DPO/ORPO run without hitting a real fusion-mlx.
    # Record create_dpo_job/create_orpo_job calls for assertions.
    calls: list[dict] = []

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def create_dpo_job(
            self, model_id, preference_pairs, config=None, adapter_name="", method="dpo"
        ):
            calls.append(
                {
                    "method": method,
                    "model_id": model_id,
                    "preference_pairs": preference_pairs,
                    "config": config,
                    "adapter_name": adapter_name,
                }
            )
            return {"job_id": "fake-pref-job", "status": "queued"}

        def create_orpo_job(
            self, model_id, preference_pairs, config=None, adapter_name=""
        ):
            return self.create_dpo_job(
                model_id, preference_pairs, config, adapter_name, method="orpo"
            )

        def wait_for_dpo_job(self, job_id, on_progress=None, **kw):
            return {
                "status": final_status,
                "adapter_path": "/fake/adapters/dpo/adapter",
                "adapter_name": "fake-adapter",
            }

    import fusion_trainer.rlsl.dpo as dpo_mod
    import fusion_trainer.rlsl.orpo as orpo_mod

    monkeypatch.setattr(dpo_mod, "MLXFineTuneClient", _FakeClient)
    monkeypatch.setattr(orpo_mod, "MLXFineTuneClient", _FakeClient)
    return calls


def _patch_reward_client(monkeypatch, final_status="completed", progress=None):
    # Patch MLXFineTuneClient so RewardTrainer runs without hitting a real fusion-mlx.
    # Record create_reward_job calls for assertions.
    calls: list[dict] = []

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def create_reward_job(
            self, model_id, preference_pairs, config=None, adapter_name=""
        ):
            calls.append(
                {
                    "model_id": model_id,
                    "preference_pairs": preference_pairs,
                    "config": config,
                    "adapter_name": adapter_name,
                }
            )
            return {"job_id": "fake-reward-job", "status": "queued"}

        def wait_for_reward_job(self, job_id, on_progress=None, **kw):
            return {
                "status": final_status,
                "adapter_path": "/fake/adapters/reward/adapter",
                "adapter_name": "fake-reward-adapter",
                "progress": progress
                or {"iter": 4, "loss": 0.01, "reward_margin": 5.0, "acc_chosen": 1.0},
            }

        def score_reward(self, model_id, adapter_name, prompt, completions):
            # Default real RM scoring (not length fallback), so predict goes through #431.
            return {
                "rewards": [0.9, 0.1],
                "model_id": model_id,
                "adapter_name": adapter_name,
            }

    import fusion_trainer.rlsl.reward as reward_mod

    monkeypatch.setattr(reward_mod, "MLXFineTuneClient", _FakeClient)
    return calls


def _patch_grpo_and_score_client(monkeypatch):
    # Patch fusion_trainer.mlx_client.MLXFineTuneClient (Phase2 does a local
    # import inside _run_rlsl), providing
    # create_grpo_job/wait_for_grpo_job/score_reward.
    # score_reward is called back by RMRewardServer (returns real reward, not
    # the length fallback).
    calls: dict = {"create": [], "score": []}

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def create_grpo_job(self, model_id, prompts, config=None, adapter_name=""):
            calls["create"].append(
                {
                    "model_id": model_id,
                    "prompts": prompts,
                    "config": config or {},
                    "adapter_name": adapter_name,
                }
            )
            return {"job_id": "fake-grpo-job", "status": "queued"}

        def wait_for_grpo_job(self, job_id, on_progress=None, **kw):
            return {
                "status": "completed",
                "adapter_path": "/fake/adapters/rlsl_grpo",
                "adapter_name": "test_rlsl_grpo",
                "progress": {"mean_reward": 0.83, "loss": 1.2, "mean_ratio": 1.0},
            }

        def score_reward(self, model_id, adapter_name, prompt, completions):
            calls["score"].append(
                {
                    "model_id": model_id,
                    "adapter_name": adapter_name,
                    "prompt": prompt,
                    "completions": completions,
                }
            )
            # Real RM score (not the length fallback 58.0); verifies loop scoring goes through the RM.
            return {
                "rewards": [0.9, 0.1],
                "model_id": model_id,
                "adapter_name": adapter_name,
            }

    import fusion_trainer.mlx_client as client_mod

    monkeypatch.setattr(client_mod, "MLXFineTuneClient", _FakeClient)
    return calls


# ===========================================================================
# RewardTrainer
# ===========================================================================


class TestRewardTrainer:
    def test_instantiate(self):
        trainer = RewardTrainer(_make_config())
        assert trainer is not None

    def test_train_real(self, monkeypatch):
        # fusion-mlx #424 landed: reward really trained via /admin/api/fine-tune/reward/jobs.
        # Patch must happen before instantiation (RewardTrainer.__init__ creates the client).
        calls = _patch_reward_client(monkeypatch)
        trainer = RewardTrainer(_make_config("rlsl"))
        data = _make_preference_data(4)
        result = trainer.train(data)
        assert result["status"] == "completed"
        assert result["method"] == "reward_model"
        assert result["num_pairs"] == 4
        assert result["loss"] is not None
        assert result["reward_margin"] == 5.0
        assert calls[0]["model_id"] == "test-model"
        assert len(calls[0]["preference_pairs"]) == 4
        assert calls[0]["preference_pairs"][0]["prompt"] == "Q0"
        assert "learning_rate" in calls[0]["config"]

    def test_train_no_model_raises(self, monkeypatch):
        _patch_reward_client(monkeypatch)
        config = _make_config("rlsl")
        config.sft.model = ""
        trainer = RewardTrainer(config)
        with pytest.raises(ValueError, match="sft.model"):
            trainer.train(_make_preference_data(2))

    def test_train_empty(self):
        trainer = RewardTrainer(_make_config("rlsl"))
        result = trainer.train([])
        assert result["num_pairs"] == 0

    def test_train_failure_propagates(self, monkeypatch):
        _patch_reward_client(monkeypatch, final_status="failed")
        trainer = RewardTrainer(_make_config("rlsl"))
        result = trainer.train(_make_preference_data(2))
        assert result["status"] == "failed"
        assert result["method"] == "reward_model"

    def test_predict_without_trained_adapter_raises(self):
        # No train() first -> no adapter -> fail visibly (points at #431).
        trainer = RewardTrainer(_make_config("rlsl"))
        with pytest.raises(RLSLUnsupportedError, match="train\\(\\) first"):
            trainer.predict("/fake/model", ["hello", "world"])

    def test_predict_real_via_score_reward(self, monkeypatch):
        # After train(), predict scores via upstream reward/score (#431).
        _patch_reward_client(monkeypatch)
        trainer = RewardTrainer(_make_config("rlsl"))
        trainer.train(_make_preference_data(2))
        rewards = trainer.predict("/fake/model", ["good ans", "bad ans"])
        assert rewards == [0.9, 0.1]
        assert trainer._adapter_name == "fake-reward-adapter"


# ===========================================================================
# DPOTrainer
# ===========================================================================


class TestDPOTrainer:
    def test_instantiate(self):
        trainer = DPOTrainer(_make_config("dpo"))
        assert trainer is not None

    def test_train_real(self, monkeypatch):
        # fusion-mlx #399 landed: DPO really trained via /admin/api/fine-tune/dpo/jobs.
        # Patch must happen before instantiation (DPOTrainer.__init__ creates the client).
        calls = _patch_pref_client(monkeypatch)
        trainer = DPOTrainer(_make_config("dpo"))
        data = _make_preference_data(4)
        result = trainer.train(data)
        assert result["status"] == "completed"
        assert result["method"] == "dpo"
        assert result["num_pairs"] == 4
        assert calls[0]["method"] == "dpo"
        assert calls[0]["model_id"] == "test-model"
        assert len(calls[0]["preference_pairs"]) == 4
        assert calls[0]["preference_pairs"][0]["prompt"] == "Q0"
        assert "beta" in calls[0]["config"]

    def test_train_no_model_raises(self, monkeypatch):
        _patch_pref_client(monkeypatch)
        config = _make_config("dpo")
        config.sft.model = ""
        trainer = DPOTrainer(config)
        with pytest.raises(ValueError, match="sft.model"):
            trainer.train(_make_preference_data(2))

    def test_train_empty(self):
        trainer = DPOTrainer(_make_config("dpo"))
        result = trainer.train([])
        assert result["num_pairs"] == 0

    def test_chaining_includes_init_adapter_path(self, monkeypatch):
        # #1149: init_adapter_path flows into the fusion-mlx DPO job config.
        calls = _patch_pref_client(monkeypatch)
        trainer = DPOTrainer(_make_config("dpo", init_adapter_path="/sft/adapter"))
        trainer.train(_make_preference_data(2))
        assert calls[0]["config"]["init_adapter_path"] == "/sft/adapter"

    def test_no_chaining_omits_init_adapter_path(self, monkeypatch):
        # Empty init_adapter_path must NOT appear in config (backward compat).
        calls = _patch_pref_client(monkeypatch)
        trainer = DPOTrainer(_make_config("dpo"))
        trainer.train(_make_preference_data(2))
        assert "init_adapter_path" not in calls[0]["config"]

    def test_grad_checkpointing_included_when_on(self, monkeypatch):
        # #83: gradient_checkpointing=True flows into the fusion-mlx DPO job
        # config (DPO loss graph holds chosen+rejected forwards, ~2x SFT
        # activation memory — 27B-8bit OOMs without recompute).
        calls = _patch_pref_client(monkeypatch)
        trainer = DPOTrainer(_make_config("dpo", gradient_checkpointing=True))
        trainer.train(_make_preference_data(2))
        assert calls[0]["config"]["gradient_checkpointing"] is True

    def test_grad_checkpointing_omitted_when_off(self, monkeypatch):
        # Default off: key must NOT appear (older fusion-mlx 400s on unknown keys).
        calls = _patch_pref_client(monkeypatch)
        trainer = DPOTrainer(_make_config("dpo"))
        trainer.train(_make_preference_data(2))
        assert "gradient_checkpointing" not in calls[0]["config"]

    def test_keep_ref_resident_included_when_on(self, monkeypatch):
        # #83: keep_ref_resident=True flows into the fusion-mlx DPO job config
        # (per-pair ref load-and-evict churns Metal allocations until the
        # memory_enforcer fatal-exits on large bases — fusion-mlx #1472).
        calls = _patch_pref_client(monkeypatch)
        trainer = DPOTrainer(_make_config("dpo", keep_ref_resident=True))
        trainer.train(_make_preference_data(2))
        assert calls[0]["config"]["keep_ref_resident"] is True

    def test_keep_ref_resident_omitted_when_off(self, monkeypatch):
        # Default off: key must NOT appear (older fusion-mlx 400s on unknown keys).
        calls = _patch_pref_client(monkeypatch)
        trainer = DPOTrainer(_make_config("dpo"))
        trainer.train(_make_preference_data(2))
        assert "keep_ref_resident" not in calls[0]["config"]


# ===========================================================================
# ORPOTrainer
# ===========================================================================


class TestORPOTrainer:
    def test_instantiate(self):
        trainer = ORPOTrainer(_make_config("orpo"))
        assert trainer is not None

    def test_train_real(self, monkeypatch):
        # fusion-mlx #399 landed: ORPO really trained via /admin/api/fine-tune/orpo/jobs.
        calls = _patch_pref_client(monkeypatch)
        trainer = ORPOTrainer(_make_config("orpo"))
        data = _make_preference_data(3)
        result = trainer.train(data)
        assert result["status"] == "completed"
        assert result["method"] == "orpo"
        assert result["num_pairs"] == 3
        assert calls[0]["method"] == "orpo"
        assert calls[0]["model_id"] == "test-model"
        assert "lambda_odds" in calls[0]["config"]

    def test_train_no_model_raises(self, monkeypatch):
        _patch_pref_client(monkeypatch)
        config = _make_config("orpo")
        config.sft.model = ""
        trainer = ORPOTrainer(config)
        with pytest.raises(ValueError, match="sft.model"):
            trainer.train(_make_preference_data(2))

    def test_grad_checkpointing_included_when_on(self, monkeypatch):
        # #83: same ~2x activation memory as DPO — passthrough mirrors DPO.
        calls = _patch_pref_client(monkeypatch)
        trainer = ORPOTrainer(_make_config("orpo", gradient_checkpointing=True))
        trainer.train(_make_preference_data(2))
        assert calls[0]["config"]["gradient_checkpointing"] is True

    def test_grad_checkpointing_omitted_when_off(self, monkeypatch):
        calls = _patch_pref_client(monkeypatch)
        trainer = ORPOTrainer(_make_config("orpo"))
        trainer.train(_make_preference_data(2))
        assert "gradient_checkpointing" not in calls[0]["config"]

    def test_train_empty(self):
        trainer = ORPOTrainer(_make_config("orpo"))
        result = trainer.train([])
        assert result["num_pairs"] == 0

    def test_chaining_includes_init_adapter_path(self, monkeypatch):
        # #1149: ORPO chains on SFT adapter too (same DPOService path).
        calls = _patch_pref_client(monkeypatch)
        trainer = ORPOTrainer(_make_config("orpo", init_adapter_path="/sft/adapter"))
        trainer.train(_make_preference_data(2))
        assert calls[0]["config"]["init_adapter_path"] == "/sft/adapter"


# ===========================================================================
# RLSLEngine
# ===========================================================================


class TestRLSLEngine:
    def test_instantiate(self):
        config = _make_config("dpo")
        engine = RLSLEngine(config)
        assert engine is not None

    def test_run_dpo_with_path(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "pref.jsonl"
            import json

            with open(data_path, "w") as f:
                for i in range(3):
                    f.write(
                        json.dumps({"prompt": f"Q{i}", "chosen": "c", "rejected": "r"})
                        + "\n"
                    )
            config = TrainerConfig(
                dataset=DatasetConfig(path=str(data_path)),
                sft=SFTConfig(model="test-model"),
                rlsl=RLSLConfig(method="dpo", run_name="test_dpo"),
                cache_path=tmpdir,
            )
            calls = _patch_pref_client(monkeypatch)
            engine = RLSLEngine(config)
            result = engine.run()
            assert result["status"] == "completed"
            assert calls[0]["method"] == "dpo"
            assert len(calls[0]["preference_pairs"]) == 3

    def test_run_dpo_chains_on_sft_adapter(self, monkeypatch):
        # #1149 end-to-end: RLSLConfig.init_adapter_path → fusion-mlx job config.
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "pref.jsonl"
            import json

            with open(data_path, "w") as f:
                for i in range(3):
                    f.write(
                        json.dumps({"prompt": f"Q{i}", "chosen": "c", "rejected": "r"})
                        + "\n"
                    )
            config = TrainerConfig(
                dataset=DatasetConfig(path=str(data_path)),
                sft=SFTConfig(model="test-model"),
                rlsl=RLSLConfig(
                    method="dpo",
                    run_name="test_dpo_chain",
                    init_adapter_path="/sft/adp",
                ),
                cache_path=tmpdir,
            )
            calls = _patch_pref_client(monkeypatch)
            engine = RLSLEngine(config)
            result = engine.run()
            assert result["status"] == "completed"
            assert calls[0]["config"]["init_adapter_path"] == "/sft/adp"

    def test_resolve_resume_rft_stages_init_adapter(self, tmp_path, monkeypatch):
        checkpoint_dir = (
            tmp_path
            / ".fusion-mlx"
            / "adapters"
            / "test-model"
            / "rft_resume"
        )
        checkpoint_dir.mkdir(parents=True)
        checkpoint = checkpoint_dir / "000030_adapters.safetensors"
        checkpoint.write_bytes(b"adapter weights")
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        config = _make_config(
            "grpo",
            run_name="rft_resume",
            grpo_backend="rft",
            output_dir=str(tmp_path / "out"),
        )
        engine = RLSLEngine(config)
        engine._resolve_rl_resume()
        staged_dir = Path(config.rlsl.output_dir) / "resume_stage"
        staged = staged_dir / "adapters.safetensors"
        assert config.rlsl.init_adapter_path == str(staged_dir)
        assert staged.read_bytes() == b"adapter weights"

    def test_run_orpo(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "pref.jsonl"
            import json

            with open(data_path, "w") as f:
                for i in range(3):
                    f.write(
                        json.dumps({"prompt": f"Q{i}", "chosen": "c", "rejected": "r"})
                        + "\n"
                    )
            config = TrainerConfig(
                dataset=DatasetConfig(path=str(data_path)),
                sft=SFTConfig(model="test-model"),
                rlsl=RLSLConfig(method="orpo", run_name="test_orpo"),
                cache_path=tmpdir,
            )
            calls = _patch_pref_client(monkeypatch)
            engine = RLSLEngine(config)
            result = engine.run()
            assert result["status"] == "completed"
            assert calls[0]["method"] == "orpo"

    def test_run_rlsl(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "pref.jsonl"
            import json

            with open(data_path, "w") as f:
                for i in range(3):
                    f.write(
                        json.dumps({"prompt": f"Q{i}", "chosen": "c", "rejected": "r"})
                        + "\n"
                    )
            config = TrainerConfig(
                dataset=DatasetConfig(path=str(data_path)),
                sft=SFTConfig(model="test-model"),
                rlsl=RLSLConfig(
                    method="rlsl", reward_model="test-rm", run_name="test_rlsl"
                ),
                cache_path=tmpdir,
            )
            # RLSL loop: Phase1 RM training (#424) -> Phase2 real GRPO (#363),
            # reward signal via the local RM reward server -> upstream reward/score (#431).
            _patch_reward_client(monkeypatch)
            grpo_calls = _patch_grpo_and_score_client(monkeypatch)
            engine = RLSLEngine(config)
            result = engine.run()
            assert result["status"] == "completed"
            assert result["method"] == "rlsl"
            assert result["reward_model"]["status"] == "completed"
            assert result["phase2"]["method"] == "grpo"
            assert result["phase2"]["backend"] == "grpo"
            assert result["phase2"]["mean_reward"] == 0.83
            assert grpo_calls["create"][0]["model_id"] == "test-model"
            assert grpo_calls["create"][0]["adapter_name"].startswith("test_rlsl_grpo_")
            assert "reward_endpoint" in grpo_calls["create"][0]["config"]
            # fusion-mlx #1768: default objective key omitted (older engines 400).
            assert "objective" not in grpo_calls["create"][0]["config"]

    def test_run_rlsl_cispo_objective(self, monkeypatch):
        # fusion-mlx #1768/#1772 (v0.10.81): grpo_objective="cispo" forwards
        # objective + cispo_epsilon into the GRPO job config.
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "pref.jsonl"
            import json

            with open(data_path, "w") as f:
                for i in range(3):
                    f.write(
                        json.dumps({"prompt": f"Q{i}", "chosen": "c", "rejected": "r"})
                        + "\n"
                    )
            config = TrainerConfig(
                dataset=DatasetConfig(path=str(data_path)),
                sft=SFTConfig(model="test-model"),
                rlsl=RLSLConfig(
                    method="rlsl",
                    reward_model="test-rm",
                    run_name="test_rlsl_cispo",
                    grpo_objective="cispo",
                    cispo_epsilon=0.5,
                ),
                cache_path=tmpdir,
            )
            _patch_reward_client(monkeypatch)
            grpo_calls = _patch_grpo_and_score_client(monkeypatch)
            engine = RLSLEngine(config)
            result = engine.run()
            assert result["status"] == "completed"
            cfg = grpo_calls["create"][0]["config"]
            assert cfg["objective"] == "cispo"
            assert cfg["cispo_epsilon"] == 0.5

    def test_run_empty_dataset_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "empty.jsonl"
            # Create empty file
            with open(data_path, "w") as f:
                pass
            config = TrainerConfig(
                dataset=DatasetConfig(path=str(data_path)),
                rlsl=RLSLConfig(method="dpo"),
                cache_path=tmpdir,
            )
            engine = RLSLEngine(config)
            with pytest.raises(ValueError, match="No valid preference data found"):
                engine.run()

    def test_run_unknown_method(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "pref.jsonl"
            import json

            with open(data_path, "w") as f:
                f.write(
                    json.dumps({"prompt": "q", "chosen": "c", "rejected": "r"}) + "\n"
                )
            config = TrainerConfig(
                dataset=DatasetConfig(path=str(data_path)),
                rlsl=RLSLConfig(method="unknown"),  # type: ignore[arg-type]
                cache_path=tmpdir,
            )
            engine = RLSLEngine(config)
            with pytest.raises(ValueError, match="Unknown alignment method"):
                engine.run()

    def test_run_dpo_from_hub(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            hub_dir = Path(tmpdir)
            ds_dir = hub_dir / "datasets"
            ds_dir.mkdir()
            import json

            with open(ds_dir / "pref_data.jsonl", "w") as f:
                for i in range(3):
                    f.write(
                        json.dumps({"prompt": f"Q{i}", "chosen": "c", "rejected": "r"})
                        + "\n"
                    )
            config = TrainerConfig(
                dataset=DatasetConfig(hub_dataset="pref_data"),
                sft=SFTConfig(model="test-model"),
                rlsl=RLSLConfig(method="dpo", run_name="hub_dpo"),
                cache_path=tmpdir,
                model_hub_path=str(hub_dir),
            )
            calls = _patch_pref_client(monkeypatch)
            engine = RLSLEngine(config)
            result = engine.run()
            assert result["status"] == "completed"
            assert calls[0]["method"] == "dpo"
            assert len(calls[0]["preference_pairs"]) == 3

    def test_run_dpo_autogc_large_base(self, monkeypatch, caplog):
        # M1 guardrail: DPO on a >=14B base auto-enables gradient_checkpointing
        # (chosen+rejected forwards ~2x SFT activation memory, issue #83).
        import json
        import logging

        # 27B estimate exceeds this host's physical memory — the admission
        # gate is exercised by test_memory_guard; here we test the auto-GC
        # mutation only, so disable the gate for the mocked run.
        monkeypatch.setenv("FUSION_TRAINER_MEMORY_GUARD", "off")

        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "pref.jsonl"
            with open(data_path, "w") as f:
                for i in range(3):
                    f.write(
                        json.dumps({"prompt": f"Q{i}", "chosen": "c", "rejected": "r"})
                        + "\n"
                    )
            config = TrainerConfig(
                dataset=DatasetConfig(path=str(data_path)),
                sft=SFTConfig(model="Qwen3-27B-8bit"),
                rlsl=RLSLConfig(
                    method="dpo", run_name="autogc", gradient_checkpointing=False
                ),
                cache_path=tmpdir,
            )
            calls = _patch_pref_client(monkeypatch)
            engine = RLSLEngine(config)
            with caplog.at_level(
                logging.WARNING, logger="fusion_trainer.rlsl.pipeline"
            ):
                result = engine.run()
            assert result["status"] == "completed"
            assert config.rlsl.gradient_checkpointing is True
            assert calls[0]["config"]["gradient_checkpointing"] is True
            assert any("auto-enabled" in rec.message for rec in caplog.records)

    def test_run_dpo_no_autogc_small_base(self, monkeypatch):
        # Small base (<14B): no auto-enable, config untouched. Memory-guard
        # opt-out — the admission gate is host-memory-relative (CI runners
        # have ~7-14GB); this test asserts the absence of the auto-enable
        # mutation, not the gate (covered in test_memory_guard).
        import json

        monkeypatch.setenv("FUSION_TRAINER_MEMORY_GUARD", "off")
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "pref.jsonl"
            with open(data_path, "w") as f:
                for i in range(3):
                    f.write(
                        json.dumps({"prompt": f"Q{i}", "chosen": "c", "rejected": "r"})
                        + "\n"
                    )
            config = TrainerConfig(
                dataset=DatasetConfig(path=str(data_path)),
                sft=SFTConfig(model="qwen3-1.7b-4bit"),
                rlsl=RLSLConfig(
                    method="dpo", run_name="no_autogc", gradient_checkpointing=False
                ),
                cache_path=tmpdir,
            )
            _patch_pref_client(monkeypatch)
            engine = RLSLEngine(config)
            result = engine.run()
            assert result["status"] == "completed"
            assert config.rlsl.gradient_checkpointing is False

    def test_run_dpo_explicit_gc_untouched(self, monkeypatch):
        # Config explicitly set: no override either way; small base with
        # explicit True stays True without the auto-enable warning.
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "pref.jsonl"
            with open(data_path, "w") as f:
                for i in range(3):
                    f.write(
                        json.dumps({"prompt": f"Q{i}", "chosen": "c", "rejected": "r"})
                        + "\n"
                    )
            config = TrainerConfig(
                dataset=DatasetConfig(path=str(data_path)),
                sft=SFTConfig(model="test-model"),
                rlsl=RLSLConfig(
                    method="dpo", run_name="explicit_gc", gradient_checkpointing=True
                ),
                cache_path=tmpdir,
            )
            calls = _patch_pref_client(monkeypatch)
            engine = RLSLEngine(config)
            result = engine.run()
            assert result["status"] == "completed"
            assert calls[0]["config"]["gradient_checkpointing"] is True
