from copy import deepcopy
from pathlib import Path

import pytest

from fusion_trainer.joint.evaluation import JointEvaluationError, JointEvaluator
from fusion_trainer.joint.spec import load_spec, validate_spec
from fusion_trainer.rlsl.sandbox import reward_completion

SMOKE_SPEC = str(Path(__file__).parent / "fixtures" / "p7_joint_smoke_spec.json")


class FakeClient:
    def __init__(self, completions):
        self.completions = completions
        self.calls = []

    def chat_completions(
        self,
        model_id,
        messages,
        *,
        n=1,
        temperature=0.7,
        top_p=0.9,
        max_tokens=512,
        timeout=120.0,
        adapter_path="",
    ):
        self.calls.append(
            {
                "model_id": model_id,
                "messages": deepcopy(messages),
                "n": n,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "adapter_path": adapter_path,
            }
        )
        result = self.completions.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def fixture(index=1, answer=5):
    return {
        "id": f"joint-{index}",
        "name": f"joint-{index}",
        "domain": "arithmetic",
        "question": "Compute 2 + 3",
        "answer": answer,
    }


def spec():
    return validate_spec(load_spec(SMOKE_SPEC))


@pytest.mark.parametrize(
    ("completion", "expected"),
    [("<answer>5</answer>", 1.0), ("5.00001", 0.8), ("6", 0.0)],
)
def test_math_score_is_deterministic(completion, expected):
    assert reward_completion(fixture(), completion, mode="math") == expected


def test_score_pair_binds_adapter_and_separates_system_and_user():
    client = FakeClient([["<answer>5</answer>"]])
    result = JointEvaluator(client, spec()).score_pair(
        "Solve with care.", "/committed/adapter", [fixture()]
    )
    assert result["scores"] == [1.0]
    assert result["completions"] == ["<answer>5</answer>"]
    assert result["by_domain"] == {"arithmetic": 1.0}
    assert client.calls == [
        {
            "model_id": spec()["base_model"],
            "messages": [
                {"role": "system", "content": "Solve with care."},
                {"role": "user", "content": "Compute 2 + 3"},
            ],
            "n": 1,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 96,
            "adapter_path": "/committed/adapter",
        }
    ]


@pytest.mark.parametrize(
    "completion",
    [[], ["   "], ["first", "second"], [RuntimeError("transport failed")]],
)
def test_inference_and_response_faults_are_not_zero_scores(completion):
    evaluator = JointEvaluator(FakeClient([completion]), spec())
    with pytest.raises(JointEvaluationError):
        evaluator.score_pair("prompt", "", [fixture()])


def test_scorer_exception_is_infrastructure_failure(monkeypatch):
    monkeypatch.setattr(
        "fusion_trainer.joint.evaluation.reward_completion",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("scorer failed")),
    )
    evaluator = JointEvaluator(FakeClient([["5"]]), spec())
    with pytest.raises(JointEvaluationError, match="scorer"):
        evaluator.score_pair("prompt", "", [fixture()])


def joint_spec(completion_factory):
    loaded = spec()
    answers = {
        item["question"]: item["answer"]
        for item in loaded["joint_select"] + loaded["anchor"]
    }

    class OrderedClient(FakeClient):
        def chat_completions(self, *args, **kwargs):
            request = {
                "messages": deepcopy(args[1]),
                "adapter_path": kwargs.get("adapter_path", ""),
                "n": kwargs.get("n"),
                "temperature": kwargs.get("temperature"),
                "max_tokens": kwargs.get("max_tokens"),
            }
            self.calls.append(request)
            correct = answers[request["messages"][1]["content"]]
            return [completion_factory(len(self.calls), request, correct)]

    return JointEvaluator(OrderedClient([]), loaded)


def pair(prompt, adapter):
    return {"prompt": prompt, "adapter_path": adapter}


def test_prompt_scorer_budget_override_does_not_change_joint_default():
    prompt_client = FakeClient([["5"]])
    JointEvaluator(prompt_client, spec(), max_tokens=32).score_pair(
        "prompt", "", [fixture()]
    )
    joint_client = FakeClient([["5"]])
    JointEvaluator(joint_client, spec()).score_pair("prompt", "", [fixture()])
    assert prompt_client.calls[0]["max_tokens"] == 32
    assert joint_client.calls[0]["max_tokens"] == 96


def test_evaluate_round_promotes_only_paired_positive_significant_candidate():
    def completions(call, request, correct):
        if call > 64:
            return str(correct)
        if request["adapter_path"] == "/candidate":
            return str(correct)
        return str(correct + 1) if call % 2 else str(correct)

    evaluator = joint_spec(completions)
    result = evaluator.evaluate_round(
        pair("old", "/incumbent"),
        pair("new", "/candidate"),
        {"arithmetic": 0.5},
    )
    assert result["decision"] == "promote"
    assert result["gate"]["promoted"] is True
    assert result["delta"] == 0.5
    assert result["p"] < 0.05
    assert len(result["incumbent"]["scores"]) == 32
    assert result["fixture_ids"] == [
        item["id"] for item in evaluator.spec["joint_select"]
    ]
    assert result["incumbent_anchor"]["scores"] != result["incumbent"]["scores"]
    assert result["candidate_anchor"]["by_domain"] == {"arithmetic": 1.0}
    assert len(evaluator.client.calls) == 72


@pytest.mark.parametrize("mode", ["ties", "regression", "anchor"])
def test_evaluate_round_rejects_ties_regression_and_anchor_loss(mode):
    def completions(call, request, correct):
        if mode == "anchor":
            if request["messages"][0]["content"] == "new":
                return str(correct + 1) if call > 64 else str(correct)
            return str(correct)
        if mode == "regression":
            if call > 64:
                return str(correct)
            if request["adapter_path"] == "/incumbent":
                return str(correct)
            return str(correct + 1)
        return str(correct)

    evaluator = joint_spec(completions)
    result = evaluator.evaluate_round(
        pair("old", "/incumbent"),
        pair("new", "/candidate"),
        {"arithmetic": 1.0},
    )
    assert result["decision"] == "reject"
    assert result["gate"]["promoted"] is False
    assert not result["promoted"]
    if mode == "ties":
        assert result["delta"] == 0
    if mode == "regression":
        assert result["delta"] < 0
    if mode == "anchor":
        assert result["anchor"]["passed"] is False
        assert result["anchor"]["violations"] == ["arithmetic"]


def test_evaluate_round_records_underpowered_rejection():
    evaluator = joint_spec(lambda call, request, correct: str(correct))
    evaluator.spec["joint_select"] = evaluator.spec["joint_select"][:2]
    result = evaluator.evaluate_round(
        pair("old", "/incumbent"),
        pair("new", "/candidate"),
        {"arithmetic": 1.0},
    )
    assert result["decision"] == "reject"
    assert result["gate"]["gate_mode"] == "underpowered"
    assert result["p"] is None
    assert result["delta"] is None


def test_evaluation_error_does_not_call_gate(monkeypatch):
    evaluator = JointEvaluator(FakeClient([RuntimeError("offline")]), spec())
    monkeypatch.setattr(
        "fusion_trainer.joint.evaluation.gate_promotion_continuous",
        lambda *args, **kwargs: pytest.fail("gate must not run after failed rollout"),
    )
    with pytest.raises(JointEvaluationError):
        evaluator.evaluate_round(
            pair("old", ""), pair("new", "/candidate"), {"arithmetic": 1.0}
        )
