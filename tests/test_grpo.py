"""Tests for GRPO trainer + sandbox reward.

Targets: rlsl/sandbox.py, rlsl/grpo.py, rlsl/pipeline.py (grpo branch)
"""

from __future__ import annotations

import json
import math
import os
import types
from pathlib import Path

import pytest

from fusion_trainer.config import DatasetConfig, RLSLConfig, SFTConfig, TrainerConfig
from fusion_trainer.rlsl import GRPOTrainer, RLSLEngine, sandbox

# ===========================================================================
# Sandbox reward
# ===========================================================================


class TestExtractAnswer:
    def test_answer_tag(self):
        assert sandbox.extract_answer("blah <answer>42</answer> tail") == "42"

    def test_boxed(self):
        assert sandbox.extract_answer(r"The result is $\boxed{7}$ done") == "7"

    def test_final_answer_label(self):
        assert sandbox.extract_answer("Final answer: 100") == "100"

    def test_last_line_fallback(self):
        assert sandbox.extract_answer("work\n\n33") == "33"

    def test_normalizes_commas(self):
        assert sandbox.extract_answer("<answer>1,000.5</answer>") == "1000.5"


class TestRewardMath:
    def test_match(self):
        r = sandbox.reward_math({"answer": "42"}, "<answer>42</answer>")
        assert r == 1.0

    def test_mismatch(self):
        r = sandbox.reward_math({"answer": "42"}, "<answer>7</answer>")
        assert r == 0.0

    def test_numeric_close(self):
        # 3.1416 normalizes to "3.1416", 3.14159 to "3.14159" — different strings, close floats
        r = sandbox.reward_math({"answer": "3.14159"}, "<answer>3.1416</answer>")
        assert r == 0.8

    def test_no_reference(self):
        r = sandbox.reward_math({}, "<answer>5</answer>")
        assert r == 0.5


class TestRewardCode:
    def setup_method(self):
        # C2: reward_code refuses to exec without FUSION_CODE_SANDBOX_TRUSTED=1.
        # These unit tests use trusted inline fixtures, so opt in per-test.
        os.environ["FUSION_CODE_SANDBOX_TRUSTED"] = "1"
        # Force the rlimit backend: seatbelt lands in Task 3 (placeholder now).
        os.environ["FUSION_CODE_SANDBOX_BACKEND"] = "rlimit"
        import fusion_trainer.rlsl.isolation as _iso

        _iso._BACKEND = _iso._RlimitBackend()

    def teardown_method(self):
        os.environ.pop("FUSION_CODE_SANDBOX_TRUSTED", None)
        os.environ.pop("FUSION_CODE_SANDBOX_BACKEND", None)
        import fusion_trainer.rlsl.isolation as _iso

        _iso._BACKEND = None

    def test_passing_code(self):
        code = "x = 2 + 3\nassert x == 5"
        r = sandbox.reward_code({}, f"```python\n{code}\n```")
        assert r == 1.0

    def test_failing_code(self):
        code = "assert 1 == 2"
        r = sandbox.reward_code({}, f"```python\n{code}\n```")
        assert r == 0.0

    def test_no_code(self):
        assert sandbox.reward_code({}, "just text, no code") == 0.0

    def test_with_tests_field(self):
        code = "def add(a,b):\n    return a+b"
        tests = "assert add(2,3)==5"
        r = sandbox.reward_code({"tests": tests}, f"```python\n{code}\n```")
        assert r == 1.0

    def test_cpu_limit_kills_infinite_loop(self):
        # defense-in-depth: RLIMIT_CPU raises SIGXCPU on CPU-time exhaustion so
        # a runaway loop dies (exit!=0 -> reward 0.0) instead of hanging the
        # trainer. RLIMIT_CPU is enforced reliably on POSIX (unlike RLIMIT_AS,
        # which macOS often refuses to lower). 1 CPU-second budget.
        os.environ[sandbox._CPU_LIMIT_SECONDS_ENV] = "1"
        try:
            code = "while True:\n    pass"
            r = sandbox.reward_code({}, f"```python\n{code}\n```")
            assert r == 0.0
        finally:
            os.environ.pop(sandbox._CPU_LIMIT_SECONDS_ENV, None)

    def test_isolation_prelude_logged(self):
        # the fail-visible banner must reach stderr so operators know the
        # subprocess is rlimit-bounded, not a real sandbox.
        code = "assert 1 == 1"
        import subprocess as _sp
        import sys as _sys
        import tempfile as _tf
        from pathlib import Path as _Path

        with _tf.TemporaryDirectory(prefix="grpo_sandbox_") as td:
            script = _Path(td) / "sol.py"
            prelude = sandbox._build_prelude(
                sandbox._MEM_LIMIT_BYTES_ENV, sandbox._CPU_LIMIT_SECONDS_ENV
            )
            script.write_text(prelude + "\nassert 1 == 1")
            env = {
                "PATH": "/usr/bin:/bin:/usr/local/bin",
                "TMPDIR": td,
                "PYTHONPATH": "",
                sandbox._MEM_LIMIT_BYTES_ENV: str(sandbox._DEFAULT_MEM_BYTES),
                sandbox._CPU_LIMIT_SECONDS_ENV: str(sandbox._DEFAULT_CPU_SECONDS),
            }
            proc = _sp.run(
                [_sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=td,
                env=env,
            )
            assert proc.returncode == 0
            assert "rlimits applied" in proc.stderr


class TestRewardCompletion:
    def setup_method(self):
        # C2: the auto->code path (tests field present) execs code; opt in.
        os.environ["FUSION_CODE_SANDBOX_TRUSTED"] = "1"
        # Force the rlimit backend: seatbelt lands in Task 3 (placeholder now).
        os.environ["FUSION_CODE_SANDBOX_BACKEND"] = "rlimit"
        import fusion_trainer.rlsl.isolation as _iso

        _iso._BACKEND = _iso._RlimitBackend()

    def teardown_method(self):
        os.environ.pop("FUSION_CODE_SANDBOX_TRUSTED", None)
        os.environ.pop("FUSION_CODE_SANDBOX_BACKEND", None)
        import fusion_trainer.rlsl.isolation as _iso

        _iso._BACKEND = None

    def test_auto_picks_code_when_tests(self):
        sample = {"tests": "assert True"}
        r = sandbox.reward_completion(
            sample, "```python\nassert True\n```", mode="auto"
        )
        assert r == 1.0

    def test_auto_picks_math_when_answer(self):
        r = sandbox.reward_completion(
            {"answer": "5"}, "<answer>5</answer>", mode="auto"
        )
        assert r == 1.0

    def test_off_uniform(self):
        assert sandbox.reward_completion({}, "anything", mode="off") == 0.5

    def test_scale_applied(self):
        r = sandbox.reward_completion(
            {"answer": "5"}, "<answer>5</answer>", mode="math", scale=2.0
        )
        assert r == 2.0


# ===========================================================================
# GRPOTrainer — unit tests with monkeypatched HTTP
# ===========================================================================


def _make_grpo_config(**rlsl_kw) -> TrainerConfig:
    return TrainerConfig(
        dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
        sft=SFTConfig(model="test-model"),
        rlsl=RLSLConfig(method="grpo", run_name="grpo_test", **rlsl_kw),
        cache_path="/tmp",
    )


class TestGRPOTrainerUnit:
    def test_instantiate(self):
        t = GRPOTrainer(_make_grpo_config())
        assert t is not None

    def test_empty_dataset_noop(self):
        t = GRPOTrainer(_make_grpo_config())
        result = t.train([])
        assert result["status"] == "completed"
        assert result["iterations"] == 0

    def test_no_model_raises(self):
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            rlsl=RLSLConfig(method="grpo"),
            cache_path="/tmp",
        )
        t = GRPOTrainer(cfg)
        with pytest.raises(ValueError, match="GRPO needs sft.model"):
            t.train([{"prompt": "q"}])

    def test_select_top_k(self):
        samples = [
            {
                "prompt": "p",
                "completion": "c",
                "reward": 0.1,
                "advantage": -1.0,
                "sample": {},
            },
            {
                "prompt": "p",
                "completion": "c",
                "reward": 0.9,
                "advantage": 1.0,
                "sample": {},
            },
            {
                "prompt": "p",
                "completion": "c",
                "reward": 0.5,
                "advantage": 0.0,
                "sample": {},
            },
        ]
        kept = GRPOTrainer._select_top_k(samples, 2)
        assert len(kept) == 2
        assert kept[0]["advantage"] == 1.0
        assert kept[1]["advantage"] == 0.0

    def test_stage_sft_writes_messages(self, tmp_path):
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="m"),
            rlsl=RLSLConfig(method="grpo", run_name="g"),
            cache_path=str(tmp_path),
        )
        t = GRPOTrainer(cfg)
        kept = [
            {
                "prompt": "q1",
                "completion": "a1",
                "reward": 1.0,
                "advantage": 1.0,
                "sample": {},
            },
        ]
        dest = t._stage_sft(kept, 0)
        lines = Path(dest, "train.jsonl").read_text().strip().splitlines()
        assert len(lines) == 1
        obj = json.loads(lines[0])
        assert obj["messages"][0]["role"] == "user"
        assert obj["messages"][0]["content"] == "q1"
        assert obj["messages"][1]["content"] == "a1"


class TestGRPOTrainerRun:
    def _patch_http(self, monkeypatch, completions, job_status="completed"):
        """Stub _generate and _submit_sft_job so no real HTTP."""

        def fake_generate(self, prompt, n, adapter_path=""):
            return [completions[i % len(completions)] for i in range(n)]

        def fake_submit(
            self, dataset_dir, iteration, kept_count, parent_adapter_path=""
        ):
            return {
                "status": job_status,
                "adapter_path": f"/fake/adapter_iter_{iteration}",
                "adapter_name": f"grpo_iter_{iteration}",
                "job_id": f"job-{iteration}",
            }

        monkeypatch.setattr(GRPOTrainer, "_generate", fake_generate)
        monkeypatch.setattr(GRPOTrainer, "_submit_sft_job", fake_submit)

    def test_math_run_converges(self, monkeypatch, tmp_path):
        self._patch_http(
            monkeypatch, ["<answer>5</answer>", "<answer>5</answer>", "wrong", "wrong"]
        )
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="m"),
            rlsl=RLSLConfig(
                method="grpo",
                run_name="g",
                sandbox_mode="math",
                group_size=4,
                reward_top_k=1,
                grpo_iterations=2,
            ),
            cache_path=str(tmp_path),
        )
        t = GRPOTrainer(cfg)
        data = [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        result = t.train(data)
        assert result["status"] == "completed"
        assert result["method"] == "grpo"
        assert len(result["reward_trajectory"]) == 2
        assert result["final_mean_reward"] > 0.0
        assert result["adapter_path"] == "/fake/adapter_iter_1"
        assert result["sample_counts"] == [32, 32]
        assert result["expected_sample_counts"] == [32, 32]
        assert result["rollout_failures"] == [0, 0]

    def test_code_run(self, monkeypatch, tmp_path):
        # C2: code-mode sandbox only runs when FUSION_CODE_SANDBOX_TRUSTED=1
        # (refuse-to-exec on untrusted data). This test uses trusted fixtures.
        monkeypatch.setenv("FUSION_CODE_SANDBOX_TRUSTED", "1")
        # Force the rlimit backend: seatbelt lands in Task 3 (placeholder now).
        monkeypatch.setenv("FUSION_CODE_SANDBOX_BACKEND", "rlimit")
        import fusion_trainer.rlsl.isolation as _iso

        monkeypatch.setattr(_iso, "_BACKEND", _iso._RlimitBackend())
        good = "```python\nassert True\n```"
        bad = "```python\nassert 1==2\n```"
        self._patch_http(monkeypatch, [good, good, bad, bad])
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="m"),
            rlsl=RLSLConfig(
                method="grpo",
                run_name="g",
                sandbox_mode="code",
                group_size=4,
                reward_top_k=1,
                grpo_iterations=1,
            ),
            cache_path=str(tmp_path),
        )
        t = GRPOTrainer(cfg)
        data = [{"prompt": f"write assert True {i}", "tests": ""} for i in range(8)]
        result = t.train(data)
        assert result["status"] == "completed"
        assert result["reward_trajectory"][0] > 0.0

    def test_failed_job_propagates(self, monkeypatch, tmp_path):
        self._patch_http(
            monkeypatch,
            ["<answer>5</answer>", "<answer>5</answer>", "wrong", "wrong"],
            job_status="failed",
        )
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="m"),
            rlsl=RLSLConfig(
                method="grpo",
                run_name="g",
                sandbox_mode="math",
                group_size=4,
                reward_top_k=1,
                grpo_iterations=3,
            ),
            cache_path=str(tmp_path),
        )
        t = GRPOTrainer(cfg)
        data = [{"prompt": f"{i}+5", "answer": "5"} for i in range(8)]
        result = t.train(data)
        assert result["status"] == "failed"
        assert result["iteration_adapters"][0]["status"] == "failed"


class TestGRPORolloutPolicy:
    def test_generate_forwards_configured_timeout(self, monkeypatch, tmp_path):
        captured = {}

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def chat_completions_with_usage(self, *args, **kwargs):
                captured.update(kwargs)
                return ["<answer>5</answer>"], {"completion_tokens": 8}

        monkeypatch.setattr("fusion_trainer.rlsl.grpo.MLXFineTuneClient", FakeClient)
        trainer = GRPOTrainer(_make_grpo_config(request_timeout=37.5))
        trainer._rollout_completion_tokens = 0
        assert trainer._generate("2+2=?", 1) == ["<answer>5</answer>"]
        assert captured["timeout"] == 37.5

    def test_invalid_rollout_settings_fail_before_engine_use(self):
        with pytest.raises(ValueError, match="request_timeout"):
            _make_grpo_config(request_timeout=0)
        with pytest.raises(ValueError, match="on_rollout_failure"):
            _make_grpo_config(on_rollout_failure="continue")

    def test_true_grpo_rejects_trainer_side_rollout_policy(self, monkeypatch):
        trainer = GRPOTrainer(
            _make_grpo_config(grpo_backend="grpo", on_rollout_failure="skip")
        )
        monkeypatch.setattr(
            trainer,
            "_run_true_grpo",
            lambda dataset: pytest.fail("true GRPO job must not be submitted"),
        )
        with pytest.raises(ValueError, match="only supported by grpo_backend=rft"):
            trainer.train([{"prompt": "2+2=?", "answer": "4"}])


# ===========================================================================
# RFT reward gate and parent/child adapter chain
# ===========================================================================


class TestRFTParentChain:
    def _patch_rft(self, monkeypatch, completions, adapter_paths=None):
        calls = {"generate": [], "sft": [], "stage": []}
        adapter_paths = adapter_paths or [
            "/fake/adapter_iter_0",
            "/fake/adapter_iter_1",
        ]

        def fake_generate(self, prompt, n, adapter_path=""):
            calls["generate"].append(adapter_path)
            return [completions[i % len(completions)] for i in range(n)]

        def fake_stage(self, kept, iteration):
            calls["stage"].append(iteration)
            return f"/fake/staged_{iteration}"

        def fake_submit(
            self, dataset_dir, iteration, kept_count, parent_adapter_path=""
        ):
            calls["sft"].append(parent_adapter_path)
            return {
                "status": "completed",
                "adapter_path": adapter_paths[iteration],
                "adapter_name": f"grpo_iter_{iteration}",
                "job_id": f"job-{iteration}",
            }

        monkeypatch.setattr(GRPOTrainer, "_generate", fake_generate)
        monkeypatch.setattr(GRPOTrainer, "_stage_sft", fake_stage)
        monkeypatch.setattr(GRPOTrainer, "_submit_sft_job", fake_submit)
        return calls

    def _config(self, tmp_path, **kwargs):
        return TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="m"),
            rlsl=RLSLConfig(
                method="grpo",
                run_name="g",
                sandbox_mode="math",
                group_size=4,
                reward_top_k=1,
                **kwargs,
            ),
            cache_path=str(tmp_path),
        )

    def test_significant_rewards_continue_parent_adapter(self, monkeypatch, tmp_path):
        calls = self._patch_rft(
            monkeypatch,
            ["<answer>5</answer>", "<answer>5</answer>", "wrong", "wrong"],
        )
        cfg = self._config(
            tmp_path, grpo_iterations=2, init_adapter_path="/incumbent/adapter"
        )
        data = [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        result = GRPOTrainer(cfg).train(data)
        assert result["status"] == "completed"
        assert result["backend"] == "rft"
        assert calls["generate"][:8] == ["/incumbent/adapter"] * 8
        assert calls["generate"][8:] == ["/fake/adapter_iter_0"] * 8
        assert calls["sft"] == ["/incumbent/adapter", "/fake/adapter_iter_0"]
        assert [gate["usable"] for gate in result["reward_gates"]] == [True, True]
        assert result["iteration_adapters"] == [
            {
                "iteration": 0,
                "parent_adapter_path": "/incumbent/adapter",
                "adapter_path": "/fake/adapter_iter_0",
                "status": "completed",
            },
            {
                "iteration": 1,
                "parent_adapter_path": "/fake/adapter_iter_0",
                "adapter_path": "/fake/adapter_iter_1",
                "status": "completed",
            },
        ]

    def test_equal_rewards_reject_without_staging_or_sft(self, monkeypatch, tmp_path):
        calls = self._patch_rft(monkeypatch, ["<answer>5</answer>"])
        cfg = self._config(
            tmp_path, grpo_iterations=1, init_adapter_path="/incumbent/adapter"
        )
        data = [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        result = GRPOTrainer(cfg).train(data)
        assert result["status"] == "completed_rejected"
        assert result["backend"] == "rft"
        assert result["adapter_path"] == ""
        assert calls["stage"] == []
        assert calls["sft"] == []
        assert len(result["reward_gates"]) == 1
        assert result["reward_gates"][0]["usable"] is False

    def test_completed_job_without_adapter_fails_chain(self, monkeypatch, tmp_path):
        calls = self._patch_rft(
            monkeypatch,
            ["<answer>5</answer>", "<answer>5</answer>", "wrong", "wrong"],
            adapter_paths=[""],
        )
        cfg = self._config(
            tmp_path, grpo_iterations=1, init_adapter_path="/incumbent/adapter"
        )
        data = [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        result = GRPOTrainer(cfg).train(data)
        assert result["status"] == "failed"
        assert result["adapter_path"] == ""
        assert calls["sft"] == ["/incumbent/adapter"]
        assert result["iteration_adapters"][-1]["status"] == "failed"

    def test_zero_scored_samples_fail_instead_of_completing(
        self, monkeypatch, tmp_path
    ):
        calls = self._patch_rft(monkeypatch, ["<answer>5</answer>"])
        monkeypatch.setattr(
            GRPOTrainer, "_sample_and_score", lambda *args, **kwargs: []
        )
        cfg = self._config(tmp_path, grpo_iterations=1)
        data = [{"prompt": "2+2=?", "answer": "4"}]
        result = GRPOTrainer(cfg).train(data)
        assert result["status"] == "failed"
        assert result["sample_counts"] == [0]
        assert result["adapter_path"] == ""
        assert calls["sft"] == []

    def test_rejection_after_successful_child_fails_atomic_round(
        self, monkeypatch, tmp_path
    ):
        outcomes = ["<answer>5</answer>", "<answer>5</answer>", "wrong", "wrong"]
        calls = self._patch_rft(monkeypatch, outcomes)

        def fake_sample(self, dataset, group_size, mode, scale, adapter_path=""):
            calls["generate"].append(adapter_path)
            samples = []
            for item in dataset:
                for completion in outcomes:
                    sample = {
                        "prompt": item["prompt"],
                        "completion": completion,
                        "answer": item["answer"],
                    }
                    reward = 1.0 if "5" in completion else 0.0
                    samples.append({**sample, "reward": reward, "advantage": reward})
            return samples

        monkeypatch.setattr(GRPOTrainer, "_sample_and_score", fake_sample)
        original_gate = __import__(
            "fusion_trainer.rlsl.grpo", fromlist=["select_top_k_gated"]
        ).select_top_k_gated

        def gated(*args, **kwargs):
            result = original_gate(*args, **kwargs)
            if len(calls["stage"]) == 1:
                return [], {"usable": False, "reason": "second iteration rejected"}
            return result

        monkeypatch.setattr("fusion_trainer.rlsl.grpo.select_top_k_gated", gated)
        cfg = self._config(
            tmp_path, grpo_iterations=2, init_adapter_path="/incumbent/adapter"
        )
        data = [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        result = GRPOTrainer(cfg).train(data)
        assert result["status"] == "failed"
        assert result["adapter_path"] == ""
        assert (
            result["reason"]
            == "partial child chain rejected before atomic joint promotion"
        )

    def test_partial_rollout_fails_before_reward_gate_and_sft(
        self, monkeypatch, tmp_path
    ):
        calls = self._patch_rft(monkeypatch, ["<answer>5</answer>"])

        def fake_sample(self, dataset, group_size, mode, scale, adapter_path=""):
            self._rollout_generation_failures = 1
            return [
                {
                    "prompt": item["prompt"],
                    "completion": "<answer>5</answer>",
                    "reward": 1.0,
                    "advantage": 1.0,
                    "sample": item,
                }
                for item in dataset
            ]

        monkeypatch.setattr(GRPOTrainer, "_sample_and_score", fake_sample)
        monkeypatch.setattr(
            "fusion_trainer.rlsl.grpo.select_top_k_gated",
            lambda *args, **kwargs: pytest.fail(
                "incomplete rollout must not reach the reward gate"
            ),
        )
        result = GRPOTrainer(self._config(tmp_path)).train(
            [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        )
        assert result["status"] == "failed"
        assert result["reason"] == "incomplete rollout"
        assert result["sample_counts"] == [8]
        assert result["expected_sample_counts"] == [32]
        assert result["rollout_failures"] == [1]
        assert result["adapter_path"] == ""
        assert calls["stage"] == []
        assert calls["sft"] == []

    def test_skip_allows_only_majority_successful_rollout(self, monkeypatch, tmp_path):
        calls = self._patch_rft(
            monkeypatch, ["<answer>5</answer>", "<answer>5</answer>", "wrong", "wrong"]
        )
        original_generate = GRPOTrainer._generate
        attempted = []

        def flaky_generate(self, prompt, n, adapter_path=""):
            from fusion_trainer.mlx_client import MLXFineTuneError

            attempted.append(prompt)
            if prompt == "2+7=?":
                raise MLXFineTuneError("rollout timeout")
            return original_generate(self, prompt, n, adapter_path=adapter_path)

        monkeypatch.setattr(GRPOTrainer, "_generate", flaky_generate)
        data = [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        result = GRPOTrainer(self._config(tmp_path, on_rollout_failure="skip")).train(
            data
        )
        assert result["status"] == "completed"
        assert attempted == [item["prompt"] for item in data]
        assert result["sample_counts"] == [28]
        assert result["expected_sample_counts"] == [32]
        assert result["rollout_failures"] == [1]
        assert result["partial_rollout"] is True
        assert result["on_rollout_failure"] == "skip"
        assert result["rollout_success_ratios"] == [0.875]
        assert calls["stage"] == [0]
        assert len(calls["sft"]) == 1

    def test_skip_fails_at_or_below_majority_threshold(self, monkeypatch, tmp_path):
        calls = self._patch_rft(monkeypatch, ["<answer>5</answer>"])
        original_generate = GRPOTrainer._generate

        def flaky_generate(self, prompt, n, adapter_path=""):
            from fusion_trainer.mlx_client import MLXFineTuneError

            if prompt in {"2+3=?", "2+4=?", "2+5=?", "2+6=?", "2+7=?"}:
                raise MLXFineTuneError("rollout timeout")
            return original_generate(self, prompt, n, adapter_path=adapter_path)

        monkeypatch.setattr(GRPOTrainer, "_generate", flaky_generate)
        result = GRPOTrainer(self._config(tmp_path, on_rollout_failure="skip")).train(
            [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        )
        assert result["status"] == "failed"
        assert result["reason"] == "incomplete rollout"
        assert result["sample_counts"] == [12]
        assert result["rollout_success_ratios"] == [0.375]
        assert calls["stage"] == []
        assert calls["sft"] == []

    def test_retry_makes_one_additional_attempt_per_failed_prompt(
        self, monkeypatch, tmp_path
    ):
        self._patch_rft(
            monkeypatch, ["<answer>5</answer>", "<answer>5</answer>", "wrong", "wrong"]
        )
        original_generate = GRPOTrainer._generate
        attempts = {}

        def flaky_generate(self, prompt, n, adapter_path=""):
            from fusion_trainer.mlx_client import MLXFineTuneError

            attempts[prompt] = attempts.get(prompt, 0) + 1
            if attempts[prompt] == 1:
                raise MLXFineTuneError("transient timeout")
            return original_generate(self, prompt, n, adapter_path=adapter_path)

        monkeypatch.setattr(GRPOTrainer, "_generate", flaky_generate)
        data = [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        result = GRPOTrainer(
            self._config(tmp_path, grpo_iterations=1, on_rollout_failure="retry")
        ).train(data)
        assert result["status"] == "completed"
        assert list(attempts.values()) == [2] * 8
        assert result["rollout_failures"] == [0]
        assert result["rollout_retries"] == [8]
        assert result["partial_rollout"] is False

    def test_reward_quality_gate_uses_configured_alpha(self, monkeypatch, tmp_path):
        self._patch_rft(
            monkeypatch,
            ["<answer>5</answer>", "<answer>5</answer>", "wrong", "wrong"],
        )
        captured = {}

        def fake_gate(samples, top_k, *, alpha, seed):
            captured["alpha"] = alpha
            return [], {"usable": False, "reason": "captured"}

        monkeypatch.setattr("fusion_trainer.rlsl.grpo.select_top_k_gated", fake_gate)
        cfg = self._config(tmp_path, reward_alpha=0.2)
        result = GRPOTrainer(cfg).train(
            [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        )
        assert result["status"] == "completed_rejected"
        assert captured["alpha"] == 0.2

    def test_sft_config_wires_lora_targets_and_optimizer(self, monkeypatch, tmp_path):
        # #199: distill/RFT SFT stage must forward non-default LoRA targets
        # and optimizer fields (fusion-mlx #746); defaults stay unsent.
        captured = []

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def create_job(self, **kwargs):
                captured.append(kwargs)
                return {"job_id": "job-0"}

            def wait_for_job(self, *args, **kwargs):
                return {"status": "completed", "adapter_path": "/fake/child"}

        monkeypatch.setattr("fusion_trainer.rlsl.grpo.MLXFineTuneClient", FakeClient)
        cfg = self._config(tmp_path)
        trainer = GRPOTrainer(cfg)
        trainer._submit_sft_job("/fake/staged", 0, 8)
        assert "lora_target_modules" not in captured[0]["config"]
        assert "weight_decay" not in captured[0]["config"]
        assert "max_grad_norm" not in captured[0]["config"]

        targets = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj", "experts"]
        cfg.sft.lora_target_modules = targets
        cfg.sft.weight_decay = 0.05
        cfg.sft.max_grad_norm = 0.5
        trainer._submit_sft_job("/fake/staged", 1, 8)
        assert captured[1]["config"]["lora_target_modules"] == targets
        assert captured[1]["config"]["weight_decay"] == 0.05
        assert captured[1]["config"]["max_grad_norm"] == 0.5
        assert captured[1]["config"]["lora_dropout"] == cfg.sft.lora_dropout

    def test_sft_config_uses_configured_lora_shape(self, monkeypatch, tmp_path):
        captured = []

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def create_job(self, **kwargs):
                captured.append(kwargs)
                return {"job_id": "job-0"}

            def wait_for_job(self, *args, **kwargs):
                return {"status": "completed", "adapter_path": "/fake/child"}

        monkeypatch.setattr("fusion_trainer.rlsl.grpo.MLXFineTuneClient", FakeClient)
        cfg = self._config(tmp_path)
        cfg.sft.lora_rank = 7
        cfg.sft.lora_alpha = 13.0
        trainer = GRPOTrainer(cfg)
        trainer._submit_sft_job("/fake/staged", 0, 8)
        assert captured[0]["config"]["lora_rank"] == 7
        assert captured[0]["config"]["lora_alpha"] == 13.0

    def test_child_reusing_parent_path_fails_before_overwrite(
        self, monkeypatch, tmp_path
    ):
        calls = self._patch_rft(
            monkeypatch,
            ["<answer>5</answer>", "<answer>5</answer>", "wrong", "wrong"],
            adapter_paths=["/incumbent/adapter"],
        )
        cfg = self._config(
            tmp_path, grpo_iterations=1, init_adapter_path="/incumbent/adapter"
        )
        result = GRPOTrainer(cfg).train(
            [{"prompt": f"2+{i}=?", "answer": "5"} for i in range(8)]
        )
        assert result["status"] == "failed"
        assert result["adapter_path"] == ""
        assert (
            result["reason"]
            == "child adapter path must differ from parent adapter path"
        )
        assert result["iteration_adapters"][0]["status"] == "failed"

    def test_sft_config_warm_starts_parent(self, monkeypatch, tmp_path):
        captured = []

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def create_job(self, **kwargs):
                captured.append(kwargs)
                return {"job_id": "job-0"}

            def wait_for_job(self, *args, **kwargs):
                return {
                    "status": "completed",
                    "adapter_path": "/fake/child",
                    "adapter_name": "child",
                }

        monkeypatch.setattr("fusion_trainer.rlsl.grpo.MLXFineTuneClient", FakeClient)
        trainer = GRPOTrainer(
            self._config(tmp_path, init_adapter_path="/incumbent/adapter")
        )
        result = trainer._submit_sft_job("/fake/staged", 0, 8, "/incumbent/adapter")
        assert result["status"] == "completed"
        assert captured[0]["config"]["init_adapter_path"] == "/incumbent/adapter"
        trainer._submit_sft_job("/fake/staged", 1, 8, "/fake/child")
        assert captured[1]["config"]["init_adapter_path"] == "/fake/child"
        assert captured[0]["adapter_name"] != captured[1]["adapter_name"]


# ===========================================================================
# RLSLEngine — grpo dispatch
# ===========================================================================


class TestRLSLEngineGRPO:
    def test_run_grpo_dispatch(self, monkeypatch, tmp_path):
        data_path = tmp_path / "grpo.jsonl"
        with open(data_path, "w") as f:
            f.write(json.dumps({"prompt": "2+2=?", "answer": "4"}) + "\n")

        called = {}

        def fake_train(self, dataset):
            called["dataset"] = dataset
            return {
                "status": "completed",
                "method": "grpo",
                "num_prompts": len(dataset),
            }

        monkeypatch.setattr(GRPOTrainer, "train", fake_train)

        cfg = TrainerConfig(
            dataset=DatasetConfig(path=str(data_path)),
            sft=SFTConfig(model="m"),
            rlsl=RLSLConfig(method="grpo", run_name="g"),
            cache_path=str(tmp_path),
        )
        engine = RLSLEngine(cfg)
        result = engine.run()
        assert result["method"] == "grpo"
        assert called["dataset"][0]["prompt"] == "2+2=?"

    def test_run_grpo_empty_raises(self, tmp_path):
        data_path = tmp_path / "empty.jsonl"
        with open(data_path, "w") as f:
            pass
        cfg = TrainerConfig(
            dataset=DatasetConfig(path=str(data_path)),
            sft=SFTConfig(model="m"),
            rlsl=RLSLConfig(method="grpo"),
            cache_path=str(tmp_path),
        )
        engine = RLSLEngine(cfg)
        with pytest.raises(ValueError, match="No valid GRPO prompt data found"):
            engine.run()


# ===========================================================================
# RewardServer — local HTTP reward endpoint for true GRPO
# ===========================================================================


class TestRewardServer:
    def test_scores_via_sandbox(self):
        import httpx

        from fusion_trainer.rlsl.reward_server import RewardServer

        dataset = [{"prompt": "2+3=?", "answer": "5"}]
        srv = RewardServer(dataset, mode="math", scale=1.0)
        endpoint = srv.start()
        try:
            resp = httpx.post(
                endpoint,
                json={
                    "prompt": "2+3=?",
                    "completions": ["<answer>5</answer>", "<answer>7</answer>"],
                },
                timeout=5.0,
                # Loopback must bypass the macOS system proxy (env/scproxy
                # picks it up and 502s random local ports)
                trust_env=False,
            )
            assert resp.status_code == 200
            rewards = resp.json()["rewards"]
            assert rewards == [1.0, 0.0]
        finally:
            srv.stop()

    def test_unknown_prompt_falls_back(self):
        import httpx

        from fusion_trainer.rlsl.reward_server import RewardServer

        srv = RewardServer([{"prompt": "known", "answer": "5"}], mode="math")
        endpoint = srv.start()
        try:
            resp = httpx.post(
                endpoint,
                json={"prompt": "unknown prompt", "completions": ["x", "y"]},
                timeout=5.0,
                trust_env=False,
            )
            assert resp.status_code == 200
            # auto/math with no reference sample -> 0.5 per completion
            rewards = resp.json()["rewards"]
            assert rewards == [0.5, 0.5]
        finally:
            srv.stop()

    def test_stop_is_idempotent(self):
        from fusion_trainer.rlsl.reward_server import RewardServer

        srv = RewardServer([], mode="off")
        srv.start()
        srv.stop()
        srv.stop()  # no error

    def test_redacted_endpoint_hides_token(self):
        # A1 (round-2 audit): endpoint URL carries the bearer token in
        # ?token=...; the redacted form must never expose it to stdout/log.
        from fusion_trainer.rlsl.reward_server import RewardServer

        srv = RewardServer([], mode="off")
        endpoint = srv.start()
        try:
            assert "token=" in endpoint, "raw endpoint must carry the token"
            redacted = srv.redacted_endpoint
            assert "<redacted>" in redacted
            # raw token value must not appear in the redacted form
            raw_token = endpoint.split("token=")[1]
            assert raw_token not in redacted
        finally:
            srv.stop()
        assert srv.redacted_endpoint == "", "cleared after stop"


# ===========================================================================
# RMRewardServer — RM-backed reward endpoint for RLSL Phase 2 (#431)
# ===========================================================================


class TestRMRewardServer:
    def test_forwards_to_score_reward(self):
        # GRPO callback {prompt, completions} -> forwards to client.score_reward (#431)
        # -> returns the real RM score. Verifies loop forwarding and parameter passing.
        import httpx

        from fusion_trainer.rlsl.rm_reward_server import RMRewardServer

        captured = {}

        class _FakeClient:
            def score_reward(self, model_id, adapter_name, prompt, completions):
                captured["model_id"] = model_id
                captured["adapter_name"] = adapter_name
                captured["prompt"] = prompt
                captured["completions"] = completions
                return {
                    "rewards": [0.9, 0.1],
                    "model_id": model_id,
                    "adapter_name": adapter_name,
                }

        srv = RMRewardServer(
            _FakeClient(), model_id="qwen-0.6b", adapter_name="rm-adapter"
        )
        endpoint = srv.start()
        try:
            resp = httpx.post(
                endpoint,
                json={"prompt": "2+3=?", "completions": ["5", "7"]},
                timeout=5.0,
                trust_env=False,
            )
            assert resp.status_code == 200
            assert resp.json()["rewards"] == [0.9, 0.1]
            assert captured["model_id"] == "qwen-0.6b"
            assert captured["adapter_name"] == "rm-adapter"
            assert captured["prompt"] == "2+3=?"
            assert captured["completions"] == ["5", "7"]
        finally:
            srv.stop()

    def test_score_error_returns_500(self):
        import httpx

        from fusion_trainer.rlsl.rm_reward_server import RMRewardServer

        class _FakeClient:
            def score_reward(self, model_id, adapter_name, prompt, completions):
                raise RuntimeError("upstream down")

        srv = RMRewardServer(_FakeClient(), model_id="m", adapter_name="a")
        endpoint = srv.start()
        try:
            resp = httpx.post(
                endpoint,
                json={"prompt": "p", "completions": ["c"]},
                timeout=5.0,
                trust_env=False,
            )
            assert resp.status_code == 500
            # A2 (round-2 audit): 500 must NOT echo the internal exception
            # string (info leak) — it returns a fixed "scoring failed" body.
            assert resp.json()["error"] == "scoring failed"
        finally:
            srv.stop()

    def test_stop_is_idempotent(self):
        from fusion_trainer.rlsl.rm_reward_server import RMRewardServer

        class _FakeClient:
            def score_reward(self, *a, **kw):
                return {"rewards": []}

        srv = RMRewardServer(_FakeClient(), model_id="m", adapter_name="a")
        srv.start()
        srv.stop()

    def test_breaker_opens_after_threshold_returns_baseline(self):
        # R13: a SUSTAINED score outage (>= _CB_FAIL_THRESHOLD consecutive
        # failures) trips the breaker to OPEN; subsequent calls short-circuit
        # to a zero-reward baseline (200) instead of 500, so the GRPO loop
        # stays responsive (degraded) while fusion-mlx recovers. A single
        # failure (below threshold) still surfaces as 500 (fail-visible).
        import httpx

        from fusion_trainer.rlsl import rm_reward_server as mod
        from fusion_trainer.rlsl.rm_reward_server import RMRewardServer

        class _FakeClient:
            def __init__(self):
                self.calls = 0

            def score_reward(self, model_id, adapter_name, prompt, completions):
                self.calls += 1
                raise RuntimeError("upstream down")

        # Force a low threshold so the test doesn't depend on the production
        # constant's value (breaks if the constant is tuned later).
        orig = mod._CB_FAIL_THRESHOLD
        mod._CB_FAIL_THRESHOLD = 2
        try:
            srv = RMRewardServer(_FakeClient(), model_id="m", adapter_name="a")
            endpoint = srv.start()
            try:
                # Below threshold: fail-visible 500.
                r1 = httpx.post(
                    endpoint,
                    json={"prompt": "p", "completions": ["c"]},
                    timeout=5.0,
                    trust_env=False,
                )
                assert r1.status_code == 500
                # 2nd consecutive failure trips the breaker -> baseline 200.
                r2 = httpx.post(
                    endpoint,
                    json={"prompt": "p", "completions": ["c"]},
                    timeout=5.0,
                    trust_env=False,
                )
                assert r2.status_code == 200
                assert r2.json()["rewards"] == [0.0]
            finally:
                srv.stop()
        finally:
            mod._CB_FAIL_THRESHOLD = orig
        srv.stop()  # no error


# ===========================================================================
# GRPOTrainer — true GRPO backend (grpo_backend="grpo")
# ===========================================================================


class TestGRPOTrueBackend:
    def _patch_grpo_client(self, monkeypatch, job_status="completed", events=None):
        """Stub MLXFineTuneClient GRPO methods so no real HTTP."""
        events = events or [
            {
                "type": "grpo_step",
                "iter": 0,
                "loss": 1.2,
                "mean_reward": 0.5,
                "mean_ratio": 1.0,
                "n_samples": 4,
            },
            {
                "type": "grpo_step",
                "iter": 1,
                "loss": 0.8,
                "mean_reward": 0.8,
                "mean_ratio": 0.9,
                "n_samples": 4,
            },
            {"type": "done", "adapter_path": "/fake/grpo_adapter"},
        ]

        class FakeClient:
            def __init__(self, *a, **kw):
                pass

            def create_grpo_job(self, model_id, prompts, config, adapter_name=""):
                return {
                    "job_id": "grpo-job-1",
                    "model_id": model_id,
                    "prompts": prompts,
                    "adapter_name": adapter_name,
                }

            def wait_for_grpo_job(
                self,
                job_id,
                on_progress=None,
                poll_interval=2.0,
                timeout=86400.0,
                is_canceled=None,
            ):
                if on_progress is not None:
                    on_progress(
                        {"job_id": job_id, "status": job_status, "events": events},
                        list(events),
                    )
                return {
                    "job_id": job_id,
                    "status": job_status,
                    "adapter_path": "/fake/grpo_adapter",
                    "adapter_name": "grpo_run",
                    "events": events,
                }

        monkeypatch.setattr("fusion_trainer.rlsl.grpo.MLXFineTuneClient", FakeClient)

    @staticmethod
    def _cap_capture_client(monkeypatch, captured):
        """Stub client that records the config sent to create_grpo_job."""

        class CapClient:
            def __init__(self, *a, **kw):
                pass

            def create_grpo_job(self, model_id, prompts, config, adapter_name=""):
                captured["config"] = config
                return {
                    "job_id": "grpo-job-cap",
                    "model_id": model_id,
                    "prompts": prompts,
                    "adapter_name": adapter_name,
                }

            def wait_for_grpo_job(
                self,
                job_id,
                on_progress=None,
                poll_interval=2.0,
                timeout=86400.0,
                is_canceled=None,
            ):
                return {
                    "job_id": job_id,
                    "status": "completed",
                    "adapter_path": "/fake/grpo_adapter",
                    "adapter_name": "grpo_run",
                    "events": [{"type": "done", "adapter_path": "/fake/grpo_adapter"}],
                }

        monkeypatch.setattr("fusion_trainer.rlsl.grpo.MLXFineTuneClient", CapClient)

    def test_true_grpo_sends_memory_cap_when_set(self, monkeypatch, tmp_path):
        captured: dict = {}
        self._cap_capture_client(monkeypatch, captured)
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="qwen-7b", memory_limit_gb=60.0),
            rlsl=RLSLConfig(
                method="grpo",
                grpo_backend="grpo",
                run_name="mem_cap",
                sandbox_mode="math",
                group_size=2,
                grpo_iterations=1,
                response_length=64,
            ),
            cache_path=str(tmp_path),
        )
        GRPOTrainer(cfg).train([{"prompt": "2+3=?", "answer": "5"}])
        assert captured["config"]["memory_limit_gb"] == 60.0

    def test_true_grpo_omits_memory_cap_when_zero(self, monkeypatch, tmp_path):
        captured: dict = {}
        self._cap_capture_client(monkeypatch, captured)
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="qwen-7b"),
            rlsl=RLSLConfig(
                method="grpo",
                grpo_backend="grpo",
                run_name="no_cap",
                sandbox_mode="math",
                group_size=2,
                grpo_iterations=1,
                response_length=64,
            ),
            cache_path=str(tmp_path),
        )
        GRPOTrainer(cfg).train([{"prompt": "2+3=?", "answer": "5"}])
        assert "memory_limit_gb" not in captured["config"]

    def test_true_grpo_completed(self, monkeypatch, tmp_path):
        self._patch_grpo_client(monkeypatch)
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="qwen-7b", lora_rank=8, lora_alpha=16.0),
            rlsl=RLSLConfig(
                method="grpo",
                grpo_backend="grpo",
                run_name="true_grpo",
                sandbox_mode="math",
                group_size=4,
                grpo_iterations=2,
                response_length=64,
            ),
            cache_path=str(tmp_path),
        )
        t = GRPOTrainer(cfg)
        data = [{"prompt": "2+3=?", "answer": "5"}]
        result = t.train(data)
        assert result["status"] == "completed"
        assert result["method"] == "grpo"
        assert result["backend"] == "grpo"
        assert result["adapter_path"] == "/fake/grpo_adapter"
        assert result["num_prompts"] == 1

    def test_true_grpo_empty_prompts_noop(self, monkeypatch, tmp_path):
        self._patch_grpo_client(monkeypatch)
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="m"),
            rlsl=RLSLConfig(method="grpo", grpo_backend="grpo", run_name="g"),
            cache_path=str(tmp_path),
        )
        t = GRPOTrainer(cfg)
        result = t.train([{"prompt": ""}, {}])
        assert result["status"] == "completed"
        assert result["iterations"] == 0
        assert result["num_prompts"] == 0

    def test_true_grpo_failed_propagates(self, monkeypatch, tmp_path):
        self._patch_grpo_client(monkeypatch, job_status="failed")
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="m"),
            rlsl=RLSLConfig(
                method="grpo",
                grpo_backend="grpo",
                run_name="g",
                sandbox_mode="off",
            ),
            cache_path=str(tmp_path),
        )
        t = GRPOTrainer(cfg)
        result = t.train([{"prompt": "q", "answer": "5"}])
        assert result["status"] == "failed"

    def test_default_backend_is_rft(self, tmp_path):
        # Without grpo_backend set, RFT path is used (existing behavior).
        cfg = TrainerConfig(
            dataset=DatasetConfig(path="/tmp/grpo.jsonl"),
            sft=SFTConfig(model="m"),
            rlsl=RLSLConfig(method="grpo", run_name="g"),
            cache_path=str(tmp_path),
        )
        assert cfg.rlsl.grpo_backend == "rft"


class TestRolloutTokensMetric:
    def test_generate_accumulates_usage_tokens(self):
        from types import SimpleNamespace

        from fusion_trainer.rlsl.grpo import GRPOTrainer

        trainer = GRPOTrainer.__new__(GRPOTrainer)
        trainer._model = "m"
        trainer._rollout_completion_tokens = 0
        calls = []

        def fake_with_usage(model_id, messages, **kw):
            calls.append(model_id)
            return (["c1", "c2"], {"completion_tokens": 41})

        trainer._client = SimpleNamespace(chat_completions_with_usage=fake_with_usage)
        trainer.rlsl_cfg = SimpleNamespace(
            temperature=1.0, top_p=1.0, response_length=64
        )
        out = GRPOTrainer._generate(trainer, "prompt", 2)
        assert out == ["c1", "c2"]
        assert trainer._rollout_completion_tokens == 41

    def test_generate_soft_fails_on_missing_usage(self):
        from types import SimpleNamespace

        from fusion_trainer.rlsl.grpo import GRPOTrainer

        trainer = GRPOTrainer.__new__(GRPOTrainer)
        trainer._model = "m"
        trainer._rollout_completion_tokens = 0
        trainer._client = SimpleNamespace(
            chat_completions_with_usage=lambda *a, **k: (["c"], {})
        )
        trainer.rlsl_cfg = SimpleNamespace(
            temperature=1.0, top_p=1.0, response_length=64
        )
        out = GRPOTrainer._generate(trainer, "prompt", 1)
        assert out == ["c"]
        assert trainer._rollout_completion_tokens == 0

    def test_client_with_usage_returns_usage_dict(self, monkeypatch):
        from fusion_trainer.mlx_client import MLXFineTuneClient

        client = MLXFineTuneClient.__new__(MLXFineTuneClient)
        captured = {}

        def fake_raw(self, model_id, messages, **kw):
            captured.update(kw)
            return (["hello"], {"completion_tokens": 7})

        monkeypatch.setattr(MLXFineTuneClient, "_chat_completions_raw", fake_raw)
        completions, usage = MLXFineTuneClient.chat_completions_with_usage(
            client, "m", [{"role": "user", "content": "p"}], n=1
        )
        assert completions == ["hello"]
        assert usage == {"completion_tokens": 7}


# ===========================================================================
# SeTPO-lite teacher anchor (trainer#128, arXiv 2611.18459)
# ===========================================================================


class TestSeTPOTeacherAnchor:
    def _trainer(self, **rlsl_kw):
        t = GRPOTrainer(_make_grpo_config(**rlsl_kw))
        return t

    @staticmethod
    def _samples():
        low = [
            {
                "prompt": "p_low",
                "completion": f"attempt {i}",
                "reward": 0.1,
                "advantage": -0.5,
                "sample": {},
            }
            for i in range(4)
        ]
        high = [
            {
                "prompt": "p_high",
                "completion": f"good {i}",
                "reward": 0.9,
                "advantage": 0.5,
                "sample": {},
            }
            for i in range(4)
        ]
        return low + high

    def test_agreement_deterministic_and_bounded(self):
        a = GRPOTrainer._teacher_agreement("Hello World", "hello world")
        b = GRPOTrainer._teacher_agreement("Hello World", "hello world")
        assert a == b == 1.0
        assert 0.0 <= GRPOTrainer._teacher_agreement("abc", "xyz") <= 1.0

    def test_anchor_off_by_default(self):
        cfg = _make_grpo_config()
        assert cfg.rlsl.teacher_model == ""

    def test_low_reward_group_boosted_high_untouched(self):
        t = self._trainer(teacher_model="teacher-x", teacher_lambda=0.5)
        t._teacher_generate = lambda prompt: "good 0"  # matches p_high-style text
        samples = self._samples()
        t._apply_teacher_anchor(samples)
        low = [s for s in samples if s["prompt"] == "p_low"]
        high = [s for s in samples if s["prompt"] == "p_high"]
        assert all(s.get("teacher_gated") for s in low)
        assert all(not s.get("teacher_gated") for s in high)
        for s in low:
            assert s["advantage"] == pytest.approx(-0.5 + 0.5 * s["teacher_agreement"])
        for s in high:
            assert s["advantage"] == 0.5

    def test_teacher_failure_fails_soft(self):
        def boom(prompt):
            raise RuntimeError("teacher down")

        t = self._trainer(teacher_model="teacher-x", teacher_lambda=0.5)
        t._teacher_generate = boom
        samples = self._samples()
        t._apply_teacher_anchor(samples)
        for s in samples:
            assert s["advantage"] in (-0.5, 0.5)
            assert "teacher_gated" not in s

    def test_high_groups_only_never_gated(self):
        t = self._trainer(teacher_model="teacher-x")
        calls = []
        t._teacher_generate = lambda prompt: calls.append(prompt) or "x"
        samples = [
            {
                "prompt": f"p{i}",
                "completion": "c",
                "reward": 1.0,
                "advantage": 0.0,
                "sample": {},
            }
            for i in range(4)
        ]
        t._apply_teacher_anchor(samples)
        assert calls == []
        assert all(s["advantage"] == 0.0 for s in samples)

    def test_token_kl_boost_uses_score_endpoint(self):
        # fusion-mlx#1779 /v1/score: agreement = exp(mean per-token logprob).
        calls = []

        class _ScoreClient:
            def score(self, model, prompt, completion, **kw):
                calls.append((model, prompt, completion))
                if "bad" in completion:
                    raise RuntimeError("score down")
                return {"logprob": -1.0, "token_count": 2, "per_token": [-0.5, -1.5]}

        t = self._trainer(
            teacher_model="teacher-x", teacher_lambda=0.5, teacher_token_kl=True
        )
        t._client = _ScoreClient()
        samples = self._samples()
        samples[0]["completion"] = "bad attempt 0"
        t._apply_teacher_anchor(samples)
        low = [s for s in samples if s["prompt"] == "p_low"]
        high = [s for s in samples if s["prompt"] == "p_high"]
        assert all(s["completion"] in [c for _, _, c in calls] for s in low)
        assert all(not s.get("teacher_gated") for s in high)
        boosted = [s for s in low if "bad" not in s["completion"]]
        failed = [s for s in low if "bad" in s["completion"]]
        for s in boosted:
            assert s["teacher_agreement"] == pytest.approx(math.exp(-1.0))
            assert s["advantage"] == pytest.approx(-0.5 + 0.5 * math.exp(-1.0))
        assert len(failed) == 1
        assert failed[0]["advantage"] == -0.5
        assert "teacher_gated" not in failed[0]

    def test_token_kl_no_reference_generation(self):
        # token mode never calls _teacher_generate (no reference sampling).

        class _ScoreClient:
            def score(self, model, prompt, completion, **kw):
                return {"logprob": 0.0, "token_count": 1, "per_token": [0.0]}

        t = self._trainer(
            teacher_model="teacher-x", teacher_lambda=0.5, teacher_token_kl=True
        )
        t._client = _ScoreClient()
        t._teacher_generate = lambda prompt: (_ for _ in ()).throw(
            AssertionError("reference generation must not run in token-kl mode")
        )
        samples = self._samples()
        t._apply_teacher_anchor(samples)
        assert all(s.get("teacher_gated") for s in samples if s["prompt"] == "p_low")


def _read_rows(dest):
    with open(Path(dest) / "train.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


class TestTeacherDemoMix:
    def _trainer(self, **rlsl_kw):
        return GRPOTrainer(_make_grpo_config(**rlsl_kw))

    def _gated_samples(self):
        ref = "the teacher way"
        return [
            {
                "prompt": "p_low",
                "completion": f"attempt {i}",
                "reward": 0.1,
                "advantage": -0.5,
                "sample": {},
                "teacher_reference": ref,
                "teacher_gated": True,
            }
            for i in range(3)
        ] + [
            {
                "prompt": "p_high",
                "completion": "good",
                "reward": 0.9,
                "advantage": 0.5,
                "sample": {},
            }
        ]

    def test_anchor_stamps_teacher_reference(self):
        t = self._trainer(teacher_model="teacher-x", teacher_lambda=0.5)
        t._teacher_generate = lambda prompt: "the teacher way"
        samples = TestSeTPOTeacherAnchor._samples()
        t._apply_teacher_anchor(samples)
        low = [s for s in samples if s["prompt"] == "p_low"]
        high = [s for s in samples if s["prompt"] == "p_high"]
        assert all(s.get("teacher_reference") == "the teacher way" for s in low)
        assert all("teacher_reference" not in s for s in high)

    def test_stage_sft_off_by_default_no_demo_rows(self, tmp_path):
        t = self._trainer()
        t._output_dir = tmp_path
        dest = t._stage_sft(self._gated_samples(), iteration=1)
        rows = _read_rows(dest)
        assert len(rows) == 4
        assert all(r["messages"][1]["content"] != "the teacher way" for r in rows)

    def test_stage_sft_mixes_teacher_demos(self, tmp_path):
        t = self._trainer(teacher_model="teacher-x", teacher_demo_mix=True)
        t._output_dir = tmp_path
        dest = t._stage_sft(self._gated_samples(), iteration=1)
        rows = _read_rows(dest)
        demos = [r for r in rows if r["messages"][1]["content"] == "the teacher way"]
        assert len(demos) == 1  # one per gated prompt, deduped
        assert demos[0]["messages"][0]["content"] == "p_low"
        assert len(rows) == 5  # 4 student rows + 1 demo row

    def test_stage_sft_demo_mix_without_references_honest(self, tmp_path):
        t = self._trainer(teacher_model="teacher-x", teacher_demo_mix=True)
        t._output_dir = tmp_path
        plain = [
            {
                "prompt": f"p{i}",
                "completion": "c",
                "reward": 1.0,
                "advantage": 0.0,
                "sample": {},
            }
            for i in range(3)
        ]
        dest = t._stage_sft(plain, iteration=1)
        rows = _read_rows(dest)
        assert len(rows) == 3  # no references carried — zero demo rows, no error


class TestRewardCapture:
    """trainer#150: rollout-level capture + reward trajectory in the result."""

    def test_reward_server_captures_rollouts(self, tmp_path):
        import httpx

        from fusion_trainer.rlsl.reward_server import RewardServer

        capture = tmp_path / "reward_rollouts.jsonl"
        dataset = [{"prompt": "2+3=?", "answer": "5"}]
        srv = RewardServer(dataset, mode="math", scale=1.0, capture_path=str(capture))
        endpoint = srv.start()
        try:
            resp = httpx.post(
                endpoint,
                json={
                    "prompt": "2+3=?",
                    "completions": ["<answer>5</answer>", "<answer>7</answer>"],
                },
                timeout=5.0,
                trust_env=False,
            )
            assert resp.status_code == 200
        finally:
            srv.stop()
        rows = [json.loads(line) for line in capture.read_text().splitlines()]
        assert len(rows) == 2
        assert [r["slot"] for r in rows] == [0, 1]
        assert rows[0]["reward"] == 1.0 and rows[1]["reward"] == 0.0
        assert rows[0]["completion_chars"] == len("<answer>5</answer>")
        assert rows[0]["prompt_key"] and rows[0]["seq"] == 1

    def test_office_capture_records_parser_status(self, tmp_path, monkeypatch):
        import httpx

        import fusion_trainer.rlsl.reward_server as reward_server
        from fusion_trainer.rlsl.reward_server import RewardServer

        monkeypatch.setattr(
            reward_server,
            "reward_completion_detail",
            lambda sample, completion, mode="auto", scale=1.0: (
                0.0,
                "no parsable ops in completion"
                if completion == "not json"
                else "ValueError: unknown op: 'frobnicate'"
                if "frobnicate" in completion
                else "",
            ),
        )
        capture = tmp_path / "reward_rollouts.jsonl"
        dataset = [
            {
                "prompt": "office",
                "task_id": "xlsx-demo",
                "reward": {"plugin": "office_execute"},
            }
        ]
        srv = RewardServer(dataset, mode="auto", capture_path=str(capture))
        endpoint = srv.start()
        try:
            resp = httpx.post(
                endpoint,
                json={
                    "prompt": "office",
                    "completions": [
                        '{"ops": [{"op": "add_sheet", "name": "Summary"}]}',
                        "not json",
                        '{"ops": []}',
                    ],
                },
                timeout=5.0,
                trust_env=False,
            )
            assert resp.status_code == 200
        finally:
            srv.stop()
        rows = [json.loads(line) for line in capture.read_text().splitlines()]
        assert [row["parsed_ok"] for row in rows] == [True, False, True]
        # trainer#154: repair-episode fields ride along on capture rows
        assert rows[0]["task_id"] == "xlsx-demo"
        assert (
            rows[0]["completion"] == '{"ops": [{"op": "add_sheet", "name": "Summary"}]}'
        )
        assert rows[0]["error_detail"] == ""
        assert rows[1]["error_detail"] == "no parsable ops in completion"
        assert rows[2]["error_detail"] == ""

    def test_capture_failure_never_fails_scoring(self, tmp_path):
        import httpx

        from fusion_trainer.rlsl.reward_server import RewardServer

        # A directory path forces the JSONL open() to fail; scoring must
        # still return 200 with correct rewards (capture is best-effort).
        srv = RewardServer(
            [{"prompt": "2+3=?", "answer": "5"}],
            mode="math",
            capture_path=str(tmp_path),
        )
        endpoint = srv.start()
        try:
            resp = httpx.post(
                endpoint,
                json={"prompt": "2+3=?", "completions": ["<answer>5</answer>"]},
                timeout=5.0,
                trust_env=False,
            )
            assert resp.status_code == 200
            assert resp.json()["rewards"] == [1.0]
        finally:
            srv.stop()

    def test_ingest_appends_reward_trajectory(self):
        from fusion_trainer.rlsl.grpo import GRPOTrainer

        events = [
            {
                "type": "grpo_step",
                "iter": 1,
                "loss": 0.5,
                "mean_reward": 0.1,
                "mean_ratio": 1.0,
                "n_samples": 24,
            },
            {
                "type": "grpo_step",
                "iter": 2,
                "loss": 0.4,
                "mean_reward": 0.3,
                "mean_ratio": 0.9,
                "n_samples": 24,
            },
        ]

        class FakeExp:
            def __init__(self):
                self.calls = []

            def log_metrics(self, step, metrics):
                self.calls.append((step, metrics))

        exp = FakeExp()
        traj: list[float] = []
        dummy_self = types.SimpleNamespace(on_event=None)
        GRPOTrainer._ingest_grpo_progress(dummy_self, {}, events, exp, traj)
        assert traj == [0.1, 0.3]
        assert len(exp.calls) == 2


class TestRewardQualityGate:
    """P3: GRPO reward quality gate — skip training when reward signal is noise."""

    def test_reward_quality_gate_passes_significant(self):
        from fusion_trainer.rlsl.grpo import reward_quality_gate

        samples = []
        for i in range(8):
            samples.append(
                {"prompt": f"p{i}", "reward": 0.1 + i * 0.01, "advantage": -1.0}
            )
            samples.append(
                {"prompt": f"p{i}", "reward": 0.9 - i * 0.01, "advantage": 1.0}
            )
        result = reward_quality_gate(samples, alpha=0.05, seed=42)
        assert result["usable"] is True
        assert result["p"] < 0.05

    def test_reward_quality_gate_blocks_noise(self):
        from fusion_trainer.rlsl.grpo import reward_quality_gate

        samples = [
            {"prompt": "p", "reward": 0.50, "advantage": 0.01},
            {"prompt": "p", "reward": 0.51, "advantage": -0.01},
            {"prompt": "p", "reward": 0.49, "advantage": 0.005},
            {"prompt": "p", "reward": 0.50, "advantage": -0.005},
        ]
        result = reward_quality_gate(samples, alpha=0.05, seed=42)
        assert result["usable"] is False

    def test_reward_quality_gate_too_few_samples(self):
        from fusion_trainer.rlsl.grpo import reward_quality_gate

        samples = [{"prompt": "p", "reward": 0.5, "advantage": 0.0}]
        result = reward_quality_gate(samples, alpha=0.05, seed=42)
        assert result["usable"] is False
        assert "insufficient" in result["reason"].lower()

    def test_reward_quality_gate_multi_prompt(self):
        from fusion_trainer.rlsl.grpo import reward_quality_gate

        samples = []
        for i in range(8):
            samples.append(
                {"prompt": f"p{i}", "reward": 0.1 + i * 0.01, "advantage": -1.0}
            )
            samples.append(
                {"prompt": f"p{i}", "reward": 0.9 - i * 0.01, "advantage": 1.0}
            )
        result = reward_quality_gate(samples, alpha=0.05, seed=42)
        assert result["usable"] is True

    def test_select_top_k_with_quality_gate(self):
        from fusion_trainer.rlsl.grpo import select_top_k_gated

        samples = [
            {"prompt": "p", "reward": 0.50, "advantage": 0.01, "completion": "a"},
            {"prompt": "p", "reward": 0.51, "advantage": -0.01, "completion": "b"},
            {"prompt": "p", "reward": 0.49, "advantage": 0.005, "completion": "c"},
            {"prompt": "p", "reward": 0.50, "advantage": -0.005, "completion": "d"},
        ]
        kept, gate_result = select_top_k_gated(samples, 2, alpha=0.05, seed=42)
        assert gate_result["usable"] is False
        assert kept == []
