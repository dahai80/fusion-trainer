# On-policy distillation (issue #145): teacher_score plugin + distiller.
from __future__ import annotations

import math

import pytest

from fusion_trainer.config import DatasetConfig, RLSLConfig, SFTConfig, TrainerConfig
from fusion_trainer.distill import (
    OnPolicyDistiller,
    build_distill_samples,
    load_prompts,
)
from fusion_trainer.rlsl.reward_plugins import get_reward_fn, list_reward_fns


def _make_config(**rlsl_kw) -> TrainerConfig:
    defaults = dict(
        method="grpo",
        grpo_backend="rft",
        sandbox_mode="auto",
        teacher_model="teacher-x",
        run_name="distill_test",
    )
    defaults.update(rlsl_kw)
    return TrainerConfig(
        dataset=DatasetConfig(path="/tmp/distill.jsonl"),
        sft=SFTConfig(model="student-x"),
        rlsl=RLSLConfig(**defaults),
        cache_path="/tmp",
    )


class _ScoreClient:
    def __init__(self, per_token=None, fail=False):
        self.per_token = per_token if per_token is not None else [-0.5, -1.5]
        self.fail = fail
        self.calls = []

    def score(self, model, prompt, completion, **kw):
        self.calls.append((model, prompt, completion))
        if self.fail:
            raise RuntimeError("engine down")
        return {
            "logprob": sum(self.per_token),
            "token_count": len(self.per_token),
            "per_token": self.per_token,
        }


class TestTeacherScorePlugin:
    def test_registered(self):
        assert "teacher_score" in list_reward_fns()
        assert callable(get_reward_fn("teacher_score"))

    def test_endorsement_is_exp_mean_logprob(self, monkeypatch):
        import fusion_trainer.rlsl.reward_plugins as rp

        client = _ScoreClient()
        monkeypatch.setitem(rp._SCORE_CLIENTS, 11434, client)
        sample = {
            "prompt": "p",
            "reward": {"plugin": "teacher_score", "args": {"model": "t"}},
        }
        score = rp.reward_teacher_score(sample, "student text", {"model": "t"})
        assert score == pytest.approx(math.exp(-1.0))
        assert client.calls == [("t", "p", "student text")]

    def test_clamped_and_fail_visible(self, monkeypatch):
        import fusion_trainer.rlsl.reward_plugins as rp

        ok = _ScoreClient(per_token=[0.1, 0.2])
        monkeypatch.setitem(rp._SCORE_CLIENTS, 11434, ok)
        sample = {"prompt": "p"}
        # positive logprobs clamp to 1.0
        assert rp.reward_teacher_score(sample, "c", {"model": "t"}) == 1.0
        # engine failure -> 0.0, loud, never fabricated
        bad = _ScoreClient(fail=True)
        monkeypatch.setitem(rp._SCORE_CLIENTS, 11435, bad)
        assert (
            rp.reward_teacher_score(sample, "c", {"model": "t", "port": 11435}) == 0.0
        )
        # no model in args -> 0.0
        assert rp.reward_teacher_score(sample, "c", {}) == 0.0

    def test_not_loaded_warms_then_retries(self, monkeypatch):
        import fusion_trainer.rlsl.reward_plugins as rp
        from fusion_trainer.mlx_client import MLXFineTuneError

        class _EvictingClient(_ScoreClient):
            def __init__(self):
                super().__init__()
                self.warmed = False

            def chat_completions(self, model, messages, **kw):
                self.warmed = True
                return ["ok"]

            def score(self, model, prompt, completion, **kw):
                if not self.warmed:
                    raise MLXFineTuneError("not loaded", status_code=409)
                return super().score(model, prompt, completion, **kw)

        client = _EvictingClient()
        monkeypatch.setitem(rp._SCORE_CLIENTS, 11434, client)
        score = rp.reward_teacher_score({"prompt": "p"}, "c", {"model": "t"})
        assert client.warmed
        assert score == pytest.approx(math.exp(-1.0))

    def test_empty_per_token_fails_visible(self, monkeypatch):
        import fusion_trainer.rlsl.reward_plugins as rp

        empty = _ScoreClient(per_token=[])
        monkeypatch.setitem(rp._SCORE_CLIENTS, 11434, empty)
        assert rp.reward_teacher_score({"prompt": "p"}, "c", {"model": "t"}) == 0.0


class TestBuildDistillSamples:
    def test_shape_and_teacher_args(self):
        samples = build_distill_samples(["a", "b"], "teacher-x")
        assert len(samples) == 2
        for s in samples:
            assert s["prompt"] in ("a", "b")
            assert s["reward"]["plugin"] == "teacher_score"
            assert s["reward"]["args"] == {"model": "teacher-x"}

    def test_empty_teacher_fails_loud(self):
        with pytest.raises(ValueError, match="teacher model"):
            build_distill_samples(["a"], "")

    def test_blank_prompt_fails_loud(self):
        with pytest.raises(ValueError, match="empty prompt"):
            build_distill_samples(["ok", "  "], "teacher-x")


class TestLoadPrompts:
    def test_plain_and_json_rows(self, tmp_path):
        p = tmp_path / "prompts.jsonl"
        p.write_text(
            '{"prompt": "one"}\n\nplain two\n{"prompt": "three"}\n',
            encoding="utf-8",
        )
        assert load_prompts(p) == ["one", "plain two", "three"]

    def test_empty_prompt_row_fails_loud(self, tmp_path):
        p = tmp_path / "prompts.jsonl"
        p.write_text('{"prompt": ""}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="line 1"):
            load_prompts(p)


class TestOnPolicyDistiller:
    def test_requires_teacher(self):
        tc = _make_config(teacher_model="")
        with pytest.raises(ValueError, match="teacher_model"):
            OnPolicyDistiller(tc)

    def test_rejects_sandbox_off(self):
        tc = _make_config(sandbox_mode="off")
        with pytest.raises(ValueError, match="teacher_score plugin"):
            OnPolicyDistiller(tc)

    def test_requires_student(self):
        tc = _make_config()
        tc.sft.model = ""
        with pytest.raises(ValueError, match="student"):
            OnPolicyDistiller(tc)

    def test_train_pins_temperature_and_delegates(self, monkeypatch):
        captured = {}

        class _FakeGRPO:
            def __init__(self, tc):
                captured["tc"] = tc

            def train(self, samples):
                captured["samples"] = samples
                return {"status": "completed", "adapter_path": "ad", "iterations": 1}

        import fusion_trainer.distill as d

        monkeypatch.setattr(d, "GRPOTrainer", _FakeGRPO)
        tc = _make_config(
            temperature=0.7,
            grpo_iterations=2,
            request_timeout=45.0,
            on_rollout_failure="skip",
        )
        result = OnPolicyDistiller(tc).train(["p1", "p2"])
        assert result["status"] == "completed"
        rlsl = captured["tc"].rlsl
        assert rlsl.temperature == 1.0  # on-policy pin, config value overridden
        assert rlsl.grpo_backend == "rft"
        assert rlsl.sandbox_mode == "auto"
        assert rlsl.teacher_model == "teacher-x"
        assert rlsl.request_timeout == 45.0
        assert rlsl.on_rollout_failure == "skip"
        assert [s["prompt"] for s in captured["samples"]] == ["p1", "p2"]
        assert all(
            s["reward"]["plugin"] == "teacher_score" for s in captured["samples"]
        )


class TestDistillCLI:
    def test_help(self):
        from typer.testing import CliRunner

        from fusion_trainer.cli import app

        r = CliRunner().invoke(app, ["distill", "--help"])
        assert r.exit_code == 0
        assert "on-policy distillation" in r.output.lower()

    def test_new_options_registered(self):
        # #199: assert on the signature, not rendered help — rich/typer
        # versions differ between local and CI and wrap help text mid-token.
        import inspect

        from fusion_trainer.cli import distill

        params = inspect.signature(distill).parameters
        assert "lora_target_modules" in params
        assert "config" in params
        assert params["lora_target_modules"].default.default == ""
        assert "request_timeout" in params
        assert "on_rollout_failure" in params
        assert (
            params["request_timeout"].default.envvar == "FUSION_TRAINER_REQUEST_TIMEOUT"
        )

    def _invoke(self, monkeypatch, tmp_path, extra_args):
        import json

        from typer.testing import CliRunner

        import fusion_trainer.distill as d
        from fusion_trainer.cli import app

        captured = {}

        class _FakeDistiller:
            def __init__(self, tc):
                captured["tc"] = tc

            def train(self, prompts):
                return {"status": "completed", "iterations": 1}

        monkeypatch.setattr(d, "OnPolicyDistiller", _FakeDistiller)
        prompts = tmp_path / "prompts.jsonl"
        prompts.write_text(json.dumps({"prompt": "p1"}) + "\n")
        args = [
            "distill",
            "--prompts",
            str(prompts),
            "--student",
            "student-x",
            "--teacher",
            "teacher-x",
            "--output-dir",
            str(tmp_path / "out"),
            *extra_args,
        ]
        r = CliRunner().invoke(app, args)
        assert r.exit_code == 0, r.output
        return captured["tc"]

    def test_lora_target_modules_flag(self, monkeypatch, tmp_path):
        # #199: explicit flag reaches SFTConfig; all-layer incl. MoE experts.
        tc = self._invoke(
            monkeypatch,
            tmp_path,
            [
                "--lora-target-modules",
                "q_proj,v_proj,gate_proj,up_proj,down_proj,experts",
            ],
        )
        assert tc.sft.lora_target_modules == [
            "q_proj",
            "v_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "experts",
        ]

    def test_rollout_policy_yaml_and_flag_precedence(self, monkeypatch, tmp_path):
        yaml_path = tmp_path / "distill.yaml"
        yaml_path.write_text(
            "rlsl:\n  request_timeout: 45.0\n  on_rollout_failure: skip\n"
        )
        tc = self._invoke(monkeypatch, tmp_path, ["--config", str(yaml_path)])
        assert tc.rlsl.request_timeout == 45.0
        assert tc.rlsl.on_rollout_failure == "skip"

        tc = self._invoke(
            monkeypatch,
            tmp_path,
            [
                "--config",
                str(yaml_path),
                "--request-timeout",
                "30",
                "--on-rollout-failure",
                "retry",
            ],
        )
        assert tc.rlsl.request_timeout == 30.0
        assert tc.rlsl.on_rollout_failure == "retry"

    def test_request_timeout_environment_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("FUSION_TRAINER_REQUEST_TIMEOUT", "75")
        tc = self._invoke(monkeypatch, tmp_path, [])
        assert tc.rlsl.request_timeout == 75.0

    def test_default_targets_unchanged(self, monkeypatch, tmp_path):
        tc = self._invoke(monkeypatch, tmp_path, [])
        assert tc.sft.lora_target_modules == ["q_proj", "v_proj", "k_proj", "o_proj"]

    def test_config_yaml_extras_and_flag_precedence(self, monkeypatch, tmp_path):
        # #199: YAML fills extras; explicit flag beats YAML module list.
        yaml_path = tmp_path / "distill.yaml"
        yaml_path.write_text(
            "sft:\n"
            "  lora_target_modules: [q_proj, v_proj]\n"
            "  lora_dropout: 0.1\n"
            "  weight_decay: 0.05\n"
            "  max_grad_norm: 0.5\n"
        )
        tc = self._invoke(
            monkeypatch,
            tmp_path,
            [
                "--config",
                str(yaml_path),
                "--lora-target-modules",
                "q_proj,gate_proj,down_proj",
            ],
        )
        assert tc.sft.lora_target_modules == ["q_proj", "gate_proj", "down_proj"]
        assert tc.sft.lora_dropout == 0.1
        assert tc.sft.weight_decay == 0.05
        assert tc.sft.max_grad_norm == 0.5

    def test_rlsl_yaml_forwards_rollout_policy(self, monkeypatch, tmp_path):
        import json

        from typer.testing import CliRunner

        import fusion_trainer.rlsl.pipeline as pipeline
        from fusion_trainer.cli import app

        captured = {}

        class FakeEngine:
            def __init__(self, tc):
                captured["tc"] = tc

            def run(self):
                return {"status": "completed", "adapter_path": "adapter"}

        dataset = tmp_path / "grpo.jsonl"
        dataset.write_text(json.dumps({"prompt": "p"}) + "\n")
        yaml_path = tmp_path / "rlsl.yaml"
        yaml_path.write_text(
            "rlsl:\n  request_timeout: 65.0\n  on_rollout_failure: retry\n"
        )
        monkeypatch.setattr(pipeline, "RLSLEngine", FakeEngine)
        result = CliRunner().invoke(
            app,
            [
                "rlsl",
                "--config",
                str(yaml_path),
                "--method",
                "grpo",
                "--model",
                "student-x",
                "--dataset",
                str(dataset),
            ],
        )
        assert result.exit_code == 0, result.output
        assert captured["tc"].rlsl.request_timeout == 65.0
        assert captured["tc"].rlsl.on_rollout_failure == "retry"

    def test_config_yaml_only(self, monkeypatch, tmp_path):
        yaml_path = tmp_path / "distill.yaml"
        yaml_path.write_text(
            "sft:\n  lora_target_modules: [q_proj, gate_proj, up_proj, down_proj]\n"
        )
        tc = self._invoke(monkeypatch, tmp_path, ["--config", str(yaml_path)])
        assert tc.sft.lora_target_modules == [
            "q_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
