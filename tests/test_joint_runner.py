import json
from copy import deepcopy
from pathlib import Path

import pytest

from fusion_trainer.joint import runner as runner_module
from fusion_trainer.joint.evaluation import JointEvaluationError
from fusion_trainer.joint.runner import JointRunner
from fusion_trainer.joint.spec import load_spec, validate_spec
from fusion_trainer.joint.state import adapter_weight_sha256, write_json_atomic

SMOKE_SPEC = str(Path(__file__).parent / "fixtures" / "p7_joint_smoke_spec.json")


class FakeClient:
    def __init__(self, model_id):
        self.model_id = model_id
        self.model_calls = 0
        self.score_calls = []

    def list_models(self):
        self.model_calls += 1
        return {"data": [{"id": self.model_id}]}

    def verify_model_loaded(self, model_id):
        self.model_calls += 1
        if model_id != self.model_id:
            raise ValueError(f"requested base model is not loaded: {model_id}")
        return True

    def verify_adapter_execution_identity(self, adapter_path, expected_sha256):
        return {
            "adapter_path": adapter_path,
            "adapter_weight_sha256": expected_sha256,
            "verified": True,
        }

    def chat_completions(self, model_id, messages, **kwargs):
        self.score_calls.append(messages)
        left, right = (
            messages[1]["content"].split("Compute ")[1].split(".")[0].split(" + ")
        )
        return [str(int(left) + int(right))]


class FakeRFT:
    outcomes = []
    configs = []
    datasets = []
    identity_checks = []

    def __init__(self, config):
        self.config = config
        self.client = FakeClient(config.sft.model)

    def train(self, dataset):
        type(self).configs.append(self.config)
        type(self).datasets.append(deepcopy(dataset))
        parent_path = self.config.rlsl.init_adapter_path
        if parent_path:
            type(self).identity_checks.append(parent_path)
            self.client.verify_adapter_execution_identity(
                parent_path,
                adapter_weight_sha256(parent_path),
            )
        outcome = deepcopy(type(self).outcomes.pop(0))
        path = outcome.get("adapter_path", "")
        if path:
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "adapters.safetensors").write_bytes(path.encode())
            self.client.verify_adapter_execution_identity(
                path,
                adapter_weight_sha256(path),
            )
        return outcome

    def close(self):
        pass


def configured(tmp_path, monkeypatch, rounds=2, adapters=None, spec_patch=None):
    raw = load_spec(SMOKE_SPEC)
    raw["rounds"] = rounds
    if spec_patch:
        spec_patch(raw)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(raw))
    resolved = validate_spec(raw)
    resolved.update(
        {
            "source_spec_sha256": "spec-hash",
            "split_sha256": {
                name: f"{name}-hash"
                for name in ("prompt_train", "adapter_train", "joint_select", "anchor")
            },
            "model_path": "/fake/model",
            "model_hashes": {"weights": "base-hash"},
        }
    )
    adapters = adapters or [f"joint-round-{i}" for i in range(1, rounds + 1)]
    FakeRFT.outcomes = [
        {
            "status": "completed",
            "adapter_path": str(tmp_path / f"candidate-{i + 1}"),
            "reward_gates": [{"promoted": True, "p": 0.01}],
            "iteration_adapters": [],
            "sample_counts": [32],
            "expected_sample_counts": [32],
            "rollout_failures": [0],
        }
        for i in range(rounds)
    ]
    FakeRFT.configs = []
    FakeRFT.datasets = []
    FakeRFT.identity_checks = []
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.resolve_spec", lambda *a, **k: deepcopy(resolved)
    )
    monkeypatch.setattr("fusion_trainer.joint.runner.GRPOTrainer", FakeRFT)
    return spec_path


def install_stages(monkeypatch, decisions):
    prompts = []
    evaluations = []

    def prompt_stage(client, spec, incumbent):
        prompts.append(deepcopy(incumbent))
        return {
            **deepcopy(incumbent),
            "prompt": f"P{len(prompts)}",
            "keeps": 1,
            "rounds": [],
        }

    def evaluate(self, incumbent, candidate, anchor_levels):
        promoted = decisions[len(evaluations)]
        evaluation = {
            "promoted": promoted,
            "decision": "promote" if promoted else "reject",
            "p": 0.01 if promoted else 1.0,
            "delta": 0.5 if promoted else 0.0,
            "gate": {"promoted": promoted, "reason": "test"},
            "anchor": {"passed": True},
            "candidate_anchor": {"by_domain": {"arithmetic": 1.0}},
        }
        evaluations.append((deepcopy(incumbent), deepcopy(candidate), evaluation))
        return evaluation

    monkeypatch.setattr("fusion_trainer.joint.runner.run_prompt_stage", prompt_stage)
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.JointEvaluator.evaluate_round", evaluate
    )
    return prompts, evaluations


def test_accept_then_reject_preserves_last_committed_pair(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch)
    prompts, evaluations = install_stages(monkeypatch, [True, False])
    runner = JointRunner(
        spec_path,
        tmp_path / "out",
        client=FakeClient(validate_spec(load_spec(spec_path))["base_model"]),
    )
    summary = runner.run(
        approve_real_model=True,
        expected_model_id=validate_spec(load_spec(spec_path))["base_model"],
    )
    state = json.loads((tmp_path / "out/state.json").read_text())
    assert summary["status"] == "completed_accepted"
    assert state["committed_round"] == 1
    assert state["incumbent"]["prompt"] == "P1"
    assert state["incumbent"]["adapter_path"] == str(tmp_path / "candidate-1")
    assert prompts[1]["prompt"] == "P1"
    assert prompts[1]["adapter_path"] == str(tmp_path / "candidate-1")
    assert evaluations[1][0]["prompt"] == "P1"
    assert FakeRFT.configs[1].rlsl.init_adapter_path == str(tmp_path / "candidate-1")
    assert FakeRFT.datasets[0][0]["prompt"].startswith("P1\n\nCompute ")
    assert FakeRFT.configs[0].rlsl.grpo_backend == "rft"
    assert FakeRFT.configs[0].dataset.max_seq_length == 512
    assert (tmp_path / "out/rounds/0002/evaluation.json").is_file()
    assert summary["final_incumbent"] == state["incumbent"]


def test_resume_after_rejection_does_not_repeat_rejected_round(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch, rounds=2)
    prompts, _ = install_stages(monkeypatch, [True, False])
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    state = json.loads((tmp_path / "out/state.json").read_text())
    assert state["committed_round"] == 1
    assert state["rounds_completed"] == 2
    prompts.clear()
    with pytest.raises(ValueError, match="exhausted"):
        runner.run(
            resume=True, approve_real_model=True, expected_model_id=raw_model(spec_path)
        )
    assert len(prompts) == 0
    assert len(FakeRFT.configs) == 2


def test_reward_rejection_writes_state_and_continues_from_base(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch)
    prompts, _ = install_stages(monkeypatch, [])
    FakeRFT.outcomes = [
        {
            "status": "completed_rejected",
            "adapter_path": "",
            "reward_gates": [{"promoted": False}],
            "sample_counts": [32],
            "expected_sample_counts": [32],
            "rollout_failures": [0],
        },
        {
            "status": "completed_rejected",
            "adapter_path": "",
            "reward_gates": [{"promoted": False}],
            "sample_counts": [32],
            "expected_sample_counts": [32],
            "rollout_failures": [0],
        },
    ]
    evaluations = []
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.JointEvaluator.evaluate_round",
        lambda *a: evaluations.append(a),
    )
    runner = JointRunner(
        spec_path,
        tmp_path / "out",
        client=FakeClient(validate_spec(load_spec(spec_path))["base_model"]),
    )
    summary = runner.run(
        approve_real_model=True,
        expected_model_id=validate_spec(load_spec(spec_path))["base_model"],
    )
    state = json.loads((tmp_path / "out/state.json").read_text())
    assert summary["status"] == "completed_rejected"
    assert state["committed_round"] == 0
    assert state["incumbent"]["adapter_path"] == ""
    assert prompts[1]["prompt"] == raw_prompt(spec_path)
    assert FakeRFT.configs[1].rlsl.init_adapter_path == ""
    assert evaluations == []
    evidence = json.loads((tmp_path / "out/rounds/0001/round.json").read_text())
    assert evidence["status"] == "completed_rejected"
    assert evidence["stage"] == "adapter"
    assert "evaluation" not in evidence


def raw_prompt(path):
    return validate_spec(load_spec(path))["incumbent_prompt"]


def test_resume_does_not_rerun_committed_round(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch, rounds=3)
    prompts, _ = install_stages(monkeypatch, [True, False, True])
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    original = JointRunner._run_round

    def interrupt_after_rejection(self, round_number, state):
        outcome = original(self, round_number, state)
        if round_number == 2:
            state["status"] = "completed_accepted"
            state["rounds_completed"] = round_number
            write_json_atomic(self.output_dir / "state.json", state)
            raise KeyboardInterrupt("interrupted after round 2")
        return outcome

    monkeypatch.setattr(JointRunner, "_run_round", interrupt_after_rejection)
    with pytest.raises(KeyboardInterrupt):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    monkeypatch.setattr(JointRunner, "_run_round", original)
    state = json.loads((tmp_path / "out/state.json").read_text())
    assert state["committed_round"] == 1
    assert state["rounds_completed"] == 2
    prompts.clear()
    resumed = runner.run(
        resume=True, approve_real_model=True, expected_model_id=raw_model(spec_path)
    )
    assert resumed["status"] == "completed_accepted"
    assert resumed["committed_round"] == 3
    assert len(prompts) == 1
    assert prompts[0]["prompt"] == "P1"
    assert len(FakeRFT.configs) == 3


def test_nonempty_output_requires_resume(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    output = tmp_path / "out"
    output.mkdir()
    (output / "partial.json").write_text("{}")
    client = FakeClient(validate_spec(load_spec(spec_path))["base_model"])
    with pytest.raises(ValueError, match="resume"):
        JointRunner(spec_path, output, client=client).run(
            approve_real_model=True, expected_model_id=client.model_id
        )
    assert client.model_calls == 0


def test_missing_model_fails_before_side_effects(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    runner = JointRunner(spec_path, tmp_path / "out", client=FakeClient("other"))
    with pytest.raises(ValueError, match="not loaded"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    assert FakeRFT.configs == []


def raw_model(path):
    return validate_spec(load_spec(path))["base_model"]


@pytest.mark.parametrize(
    "outcome,error,stage",
    [
        (
            {"status": "failed", "adapter_path": "", "reward_gates": []},
            "failed",
            "adapter",
        ),
        (
            {
                "status": "completed",
                "adapter_path": "",
                "reward_gates": [{"promoted": True}],
                "sample_counts": [32],
                "expected_sample_counts": [32],
                "rollout_failures": [0],
            },
            "adapter weights",
            "adapter",
        ),
    ],
)
def test_adapter_failures_never_evaluate_or_commit(
    tmp_path, monkeypatch, outcome, error, stage
):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    install_stages(monkeypatch, [])
    FakeRFT.outcomes = [outcome]
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    with pytest.raises(RuntimeError, match=error):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    state = json.loads((tmp_path / "out/state.json").read_text())
    assert state["committed_round"] == 0
    evidence = json.loads((tmp_path / "out/rounds/0001/round.json").read_text())
    assert evidence["stage"] == stage
    assert not (tmp_path / "out/rounds/0001/evaluation.json").exists()
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["stage"] == stage
    assert summary["committed_round"] == 0


def test_failed_round_is_persisted_and_retried_on_resume(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    prompts, _ = install_stages(monkeypatch, [True])
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.run_prompt_stage",
        lambda *a: (_ for _ in ()).throw(JointEvaluationError("prompt offline")),
    )
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    with pytest.raises(JointEvaluationError, match="prompt offline"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    state = json.loads((tmp_path / "out/state.json").read_text())
    assert state["status"] == "failed"
    assert state["failed_round"] == 1
    assert state["rounds_completed"] == 0
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.run_prompt_stage",
        lambda client, spec, incumbent: (
            prompts.append(deepcopy(incumbent))
            or {**deepcopy(incumbent), "prompt": "P1", "keeps": 1, "rounds": []}
        ),
    )
    resumed = runner.run(
        resume=True, approve_real_model=True, expected_model_id=raw_model(spec_path)
    )
    assert resumed["status"] == "completed_accepted"
    assert resumed["committed_round"] == 1
    assert len(prompts) == 1


def test_resume_preserves_prior_acceptance_after_failed_then_rejected_round(
    tmp_path, monkeypatch
):
    spec_path = configured(tmp_path, monkeypatch, rounds=2)
    install_stages(monkeypatch, [True, False])
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    original = JointRunner._run_round

    def fail_second_round(self, round_number, state):
        if round_number == 2:
            raise JointEvaluationError("round two offline")
        return original(self, round_number, state)

    monkeypatch.setattr(JointRunner, "_run_round", fail_second_round)
    with pytest.raises(JointEvaluationError, match="round two offline"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    failed = json.loads((tmp_path / "out/state.json").read_text())
    assert failed["committed_round"] == 1
    assert failed["rounds_completed"] == 1
    assert failed["status"] == "failed"
    monkeypatch.setattr(JointRunner, "_run_round", original)
    resumed = runner.run(
        resume=True, approve_real_model=True, expected_model_id=raw_model(spec_path)
    )
    assert resumed["status"] == "completed_accepted"
    assert resumed["committed_round"] == 1
    assert resumed["rounds_completed"] == 2
    assert resumed["final_incumbent"]["prompt"] == "P1"


def test_prompt_and_joint_failures_preserve_committed_state(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    install_stages(monkeypatch, [True])
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.run_prompt_stage",
        lambda *a: (_ for _ in ()).throw(JointEvaluationError("offline")),
    )
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    with pytest.raises(JointEvaluationError, match="offline"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    assert json.loads((tmp_path / "out/state.json").read_text())["committed_round"] == 0


def test_tampered_resume_rejected_before_model_calls(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch, rounds=3)
    install_stages(monkeypatch, [True, False, False])
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    original = JointRunner._run_round

    def fail_after_rejection(self, round_number, state):
        outcome = original(self, round_number, state)
        if round_number == 2:
            raise RuntimeError("inject incomplete state")
        return outcome

    monkeypatch.setattr(JointRunner, "_run_round", fail_after_rejection)
    with pytest.raises(RuntimeError, match="inject incomplete state"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    monkeypatch.setattr(JointRunner, "_run_round", original)
    state_path = tmp_path / "out/state.json"
    state = json.loads(state_path.read_text())
    state["model_hashes"] = {"weights": "tampered"}
    state_path.write_text(json.dumps(state))
    client = FakeClient(raw_model(spec_path))
    with pytest.raises(ValueError, match="model_hashes"):
        JointRunner(spec_path, tmp_path / "out", client=client).run(
            resume=True, approve_real_model=True, expected_model_id=raw_model(spec_path)
        )
    assert client.model_calls == 0


@pytest.mark.parametrize(
    "counts,failures",
    [([0], [0]), ([31], [0]), ([32], [1])],
)
def test_incomplete_reward_rejected_rollout_fails_visibly(
    tmp_path, monkeypatch, counts, failures
):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    install_stages(monkeypatch, [])
    FakeRFT.outcomes = [
        {
            "status": "completed_rejected",
            "adapter_path": "",
            "reward_gates": [{"promoted": False}],
            "sample_counts": counts,
            "expected_sample_counts": [32],
            "rollout_failures": failures,
        }
    ]
    evaluations = []
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.JointEvaluator.evaluate_round",
        lambda *args: evaluations.append(args),
    )
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    with pytest.raises(RuntimeError, match="incomplete RFT rollout"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    assert evaluations == []
    evidence = json.loads((tmp_path / "out/rounds/0001/round.json").read_text())
    assert evidence["status"] == "failed"
    assert json.loads((tmp_path / "out/summary.json").read_text())["status"] == "failed"


def test_joint_evaluation_failure_writes_failed_summary(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    install_stages(monkeypatch, [])
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.JointEvaluator.score_pair",
        lambda *args: {"by_domain": {"arithmetic": 0.0}},
    )
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.JointEvaluator.evaluate_round",
        lambda *args: (_ for _ in ()).throw(JointEvaluationError("joint offline")),
    )
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    with pytest.raises(JointEvaluationError, match="joint offline"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    state = json.loads((tmp_path / "out/state.json").read_text())
    assert state["committed_round"] == 0
    assert state["incumbent"]["adapter_path"] == ""
    evidence = json.loads((tmp_path / "out/rounds/0001/round.json").read_text())
    assert evidence["status"] == "failed"
    assert evidence["stage"] == "joint"
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["stage"] == "joint"
    assert summary["error"] == "joint offline"


def test_resume_exhausted_budget_rejected(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    install_stages(monkeypatch, [True])
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    with pytest.raises(ValueError, match="exhausted"):
        runner.run(
            resume=True, approve_real_model=True, expected_model_id=raw_model(spec_path)
        )


def test_owned_client_closes_after_success_failure_and_repeated_close(
    tmp_path, monkeypatch
):
    class OwnedClient(FakeClient):
        instances = []

        def __init__(self, *args, **kwargs):
            super().__init__(raw_model(SMOKE_SPEC))
            self.closed = 0
            type(self).instances.append(self)

        def close(self):
            self.closed += 1

    monkeypatch.setattr("fusion_trainer.joint.runner.MLXFineTuneClient", OwnedClient)
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    install_stages(monkeypatch, [False])
    runner = JointRunner(spec_path, tmp_path / "out")
    FakeRFT.outcomes = [
        {
            "status": "completed_rejected",
            "adapter_path": "",
            "reward_gates": [{"promoted": False}],
            "iteration_adapters": [],
            "sample_counts": [32],
            "expected_sample_counts": [32],
            "rollout_failures": [0],
        }
    ]
    runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    runner.close()
    runner.close()
    assert OwnedClient.instances[0].closed == 1

    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.run_prompt_stage",
        lambda *args: (_ for _ in ()).throw(JointEvaluationError("offline")),
    )
    runner = JointRunner(spec_path, tmp_path / "failed")
    with pytest.raises(JointEvaluationError, match="offline"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    assert OwnedClient.instances[-1].closed == 1


def test_injected_client_is_not_closed(tmp_path, monkeypatch):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    install_stages(monkeypatch, [False])
    client = FakeClient(raw_model(spec_path))
    client.closed = 0
    client.close = lambda: setattr(client, "closed", client.closed + 1)
    runner = JointRunner(spec_path, tmp_path / "out", client=client)
    FakeRFT.outcomes = [
        {
            "status": "completed_rejected",
            "adapter_path": "",
            "reward_gates": [{"promoted": False}],
            "iteration_adapters": [],
            "sample_counts": [32],
            "expected_sample_counts": [32],
            "rollout_failures": [0],
        }
    ]
    runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    runner.close()
    assert client.closed == 0


def test_multi_iteration_reward_rejection_with_child_adapter_fails_closed(
    tmp_path, monkeypatch
):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    raw = load_spec(spec_path)
    raw["adapter"]["iterations"] = 2
    spec_path.write_text(json.dumps(raw))
    resolved = validate_spec(raw)
    resolved.update(
        {
            "source_spec_sha256": "spec-hash",
            "split_sha256": {
                name: f"{name}-hash"
                for name in ("prompt_train", "adapter_train", "joint_select", "anchor")
            },
            "model_path": "/fake/model",
            "model_hashes": {"weights": "base-hash"},
        }
    )
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.resolve_spec", lambda *a, **k: deepcopy(resolved)
    )
    install_stages(monkeypatch, [])
    FakeRFT.outcomes = [
        {
            "status": "completed_rejected",
            "adapter_path": str(tmp_path / "partial-child"),
            "reward_gates": [{"promoted": True}, {"promoted": False}],
            "iteration_adapters": [{"status": "completed"}],
            "sample_counts": [32, 32],
            "expected_sample_counts": [32, 32],
            "rollout_failures": [0, 0],
        }
    ]
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    with pytest.raises(RuntimeError, match="partial.*reject"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))


def test_owned_real_client_rejects_candidate_adapter_without_execution_identity(
    tmp_path, monkeypatch
):
    class RealClient(FakeClient):
        verify_adapter_execution_identity = None

        def __init__(self, *args, **kwargs):
            super().__init__(raw_model(SMOKE_SPEC))

        def close(self):
            pass

    monkeypatch.setattr(runner_module, "MLXFineTuneClient", RealClient)
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    install_stages(monkeypatch, [])
    runner = JointRunner(spec_path, tmp_path / "out")
    with pytest.raises(RuntimeError, match="2018|content identity"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))


def test_injected_client_rejects_candidate_adapter_without_execution_identity(
    tmp_path, monkeypatch
):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    install_stages(monkeypatch, [])
    client = FakeClient(raw_model(spec_path))
    client.verify_adapter_execution_identity = None
    runner = JointRunner(spec_path, tmp_path / "out", client=client)
    with pytest.raises(RuntimeError, match="2018|content identity"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))


def test_injected_fake_client_preserves_adapter_orchestration_contract(
    tmp_path, monkeypatch
):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    install_stages(monkeypatch, [True])
    summary = JointRunner(
        spec_path,
        tmp_path / "out",
        client=FakeClient(raw_model(spec_path)),
    ).run(approve_real_model=True, expected_model_id=raw_model(spec_path))
    assert summary["status"] == "completed_accepted"


def test_warm_start_identity_check_precedes_rft_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner_module,
        "GRPOTrainer",
        lambda *args: (_ for _ in ()).throw(AssertionError("RFT must not start")),
    )
    runner = JointRunner(Path(SMOKE_SPEC), tmp_path / "out")
    runner.resolved = validate_spec(load_spec(SMOKE_SPEC))
    with pytest.raises(RuntimeError, match="2018|content identity"):
        runner._train_adapter(1, "P", str(tmp_path / "parent"), tmp_path)


def test_real_multi_iteration_rft_fails_before_unverified_child_rollout(
    tmp_path, monkeypatch
):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    raw = load_spec(spec_path)
    raw["adapter"]["iterations"] = 2
    spec_path.write_text(json.dumps(raw))
    resolved = validate_spec(raw)
    resolved.update(
        {
            "source_spec_sha256": "spec-hash",
            "split_sha256": {
                name: f"{name}-hash"
                for name in ("prompt_train", "adapter_train", "joint_select", "anchor")
            },
            "model_path": "/fake/model",
            "model_hashes": {"weights": "base-hash"},
        }
    )
    monkeypatch.setattr(
        runner_module, "resolve_spec", lambda *args, **kwargs: deepcopy(resolved)
    )
    install_stages(monkeypatch, [])
    monkeypatch.setattr(
        runner_module,
        "GRPOTrainer",
        lambda *args: (_ for _ in ()).throw(AssertionError("RFT must not start")),
    )
    client = FakeClient(raw_model(spec_path))
    client.verify_adapter_execution_identity = None
    runner = JointRunner(spec_path, tmp_path / "out", client=client)
    with pytest.raises(
        RuntimeError, match="multi-iteration.*2018|2018.*multi-iteration"
    ):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))


def test_nonempty_initial_adapter_requires_upstream_content_binding(
    tmp_path, monkeypatch
):
    spec_path = configured(tmp_path, monkeypatch, rounds=1)
    raw = load_spec(spec_path)
    raw["initial_adapter_path"] = str(tmp_path / "initial")
    spec_path.write_text(json.dumps(raw))
    resolved = validate_spec(raw)
    monkeypatch.setattr(
        "fusion_trainer.joint.runner.resolve_spec", lambda *a, **k: deepcopy(resolved)
    )
    runner = JointRunner(
        spec_path, tmp_path / "out", client=FakeClient(raw_model(spec_path))
    )
    with pytest.raises(ValueError, match="2018|content identity"):
        runner.run(approve_real_model=True, expected_model_id=raw_model(spec_path))


class AdapterAwareClient(FakeClient):
    def __init__(self, model_id, adapter_delta=0):
        super().__init__(model_id)
        self.adapter_delta = adapter_delta

    def chat_completions(self, model_id, messages, **kwargs):
        if kwargs.get("adapter_path") and self.adapter_delta:
            self.score_calls.append(messages)
            left, right = (
                messages[1]["content"].split("Compute ")[1].split(".")[0].split(" + ")
            )
            return [str(int(left) + int(right) + self.adapter_delta)]
        return super().chat_completions(model_id, messages, **kwargs)


def _probe_patch(monkeypatch, tmp_path):
    probes = [
        {
            "id": f"probe-{idx}",
            "domain": "arithmetic",
            "question": f"Compute {300 + idx} + {3 + idx}. Return only the integer answer.",
            "answer": 300 + idx + 3 + idx,
        }
        for idx in range(2)
    ]

    def patch(raw):
        raw["effect_probe"] = {"fixtures": deepcopy(probes), "min_differing": 1}

    return patch


def test_effect_smoke_rejects_inert_candidate_before_joint_gate(tmp_path, monkeypatch):
    spec_path = configured(
        tmp_path, monkeypatch, rounds=1, spec_patch=_probe_patch(monkeypatch, tmp_path)
    )
    runner = JointRunner(
        spec_path,
        output_dir=tmp_path / "out",
        client=FakeClient(raw_model(spec_path)),
    )
    prompts, evaluations = install_stages(monkeypatch, decisions=[True])
    summary = runner.run(
        approve_real_model=True, expected_model_id=raw_model(spec_path)
    )
    assert summary["status"] == "completed_rejected"
    assert evaluations == []
    round_json = json.loads(
        (tmp_path / "out" / "rounds" / "0001" / "round.json").read_text()
    )
    assert "effect smoke" in round_json["reason"].lower()
    assert round_json["status"] == "completed_rejected"
    probe_json = json.loads(
        (tmp_path / "out" / "rounds" / "0001" / "effect_probe.json").read_text()
    )
    assert probe_json["passed"] is False
    assert probe_json["differing"] == 0
    assert probe_json["n"] == 2


def test_effect_smoke_passing_candidate_runs_joint_gate(tmp_path, monkeypatch):
    spec_path = configured(
        tmp_path,
        monkeypatch,
        rounds=1,
        adapters=["delta-adapter"],
        spec_patch=_probe_patch(monkeypatch, tmp_path),
    )
    runner = JointRunner(
        spec_path,
        output_dir=tmp_path / "out",
        client=AdapterAwareClient(raw_model(spec_path), adapter_delta=1),
    )
    prompts, evaluations = install_stages(monkeypatch, decisions=[True])
    summary = runner.run(
        approve_real_model=True, expected_model_id=raw_model(spec_path)
    )
    assert summary["status"] == "completed_accepted"
    assert len(evaluations) == 1
    probe_json = json.loads(
        (tmp_path / "out" / "rounds" / "0001" / "effect_probe.json").read_text()
    )
    assert probe_json["passed"] is True
    assert probe_json["differing"] == 2
