import json
from pathlib import Path

import pytest

from fusion_trainer.joint.evaluation import JointEvaluationError
from fusion_trainer.joint.prompt_stage import run_prompt_stage
from fusion_trainer.joint.spec import load_spec, validate_spec

SMOKE_SPEC = str(Path(__file__).parent / "fixtures" / "p7_joint_smoke_spec.json")


class FakeClient:
    def __init__(self):
        self.calls = []
        self.proposals = []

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
                "messages": messages,
                "n": n,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "adapter_path": adapter_path,
            }
        )
        system = messages[0]["content"]
        if system.startswith("Propose"):
            assert "123" not in messages[1]["content"]
            proposal = self.proposals.pop(0)
            if isinstance(proposal, Exception):
                raise proposal
            return proposal
        prompt = system
        answer = messages[1]["content"].split("Compute ")[1].split(".")[0]
        if prompt == spec()["incumbent_prompt"]:
            return ["<answer>123</answer>"]
        left, right = (int(value) for value in answer.split(" + "))
        return [f"<answer>{left + right}</answer>"]


def spec():
    return validate_spec(load_spec(SMOKE_SPEC))


def pair(prompt=None, adapter="/round/adapter"):
    return {
        "prompt": spec()["incumbent_prompt"] if prompt is None else prompt,
        "adapter_path": adapter,
    }

    return {"prompt": prompt, "adapter_path": adapter}


def test_real_kernel_proposer_and_scorer_bind_round_adapter(monkeypatch):
    calls = []
    import fusion_harness.prompt_evolution as kernel

    original = kernel.evolve_prompt

    def recording(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr("fusion_trainer.joint.prompt_stage.evolve_prompt", recording)
    client = FakeClient()
    client.proposals = [[json.dumps({"prompt": "Return only the integer."})]]
    configured = spec()
    assert configured["prompt"]["scorer_max_tokens"] == 96
    assert configured["evaluation"]["max_tokens"] == 96
    configured["prompt"]["scorer_max_tokens"] = 32
    result = run_prompt_stage(client, configured, pair())
    assert result["prompt"] == "Return only the integer."
    assert result["keeps"] == 1
    assert calls[0]["rounds"] == 1
    assert calls[0]["trials"] == 1
    assert calls[0]["scorer_retries"] == 0
    assert calls[0]["anchor"] == "record"
    assert calls[0]["anchor_tol"] == 0.0
    assert calls[0]["min_pairs"] == 8
    assert calls[0]["seed"] == spec()["seed"]
    score_calls = [
        call
        for call in client.calls
        if not call["messages"][0]["content"].startswith("Propose")
    ]
    assert len(score_calls) == 16
    assert all(call["adapter_path"] == "/round/adapter" for call in score_calls)
    assert all(call["n"] == 1 for call in score_calls)
    assert all(call["temperature"] == 0.0 for call in score_calls)
    assert all(call["max_tokens"] == 32 for call in score_calls)
    proposal = next(
        call
        for call in client.calls
        if call["messages"][0]["content"].startswith("Propose")
    )
    assert proposal["adapter_path"] == "/round/adapter"
    assert proposal["max_tokens"] == 192
    assert "123" not in proposal["messages"][1]["content"]
    assert all(len(call["messages"]) == 2 for call in client.calls)


def test_round_two_rebuilds_closures_with_new_incumbent_adapter():
    client = FakeClient()
    client.proposals = [
        [json.dumps({"prompt": "Return only the integer."})],
        [json.dumps({"prompt": "Return only the integer."})],
    ]
    run_prompt_stage(client, spec(), pair(adapter="/round-one"))
    run_prompt_stage(client, spec(), pair(adapter="/round-two"))
    first = client.calls[:17]
    second = client.calls[17:]
    assert all(call["adapter_path"] == "/round-one" for call in first)
    assert all(call["adapter_path"] == "/round-two" for call in second)


def test_no_kept_prompt_retains_incumbent_and_records_reason():
    client = FakeClient()
    incumbent = pair(prompt=spec()["incumbent_prompt"])
    client.proposals = [[json.dumps({"prompt": incumbent["prompt"]})]]
    result = run_prompt_stage(client, spec(), incumbent)
    assert result["prompt"] == incumbent["prompt"]
    assert result["keeps"] == 0
    assert result["retained_reason"] == "kernel kept no candidate"


@pytest.mark.parametrize(
    "proposal",
    [
        [""],
        [],
        ["not json"],
        [json.dumps({"prompt": "   "})],
        [json.dumps({"prompt": "first"}), json.dumps({"prompt": "second"})],
        [RuntimeError("transport failed")],
    ],
)
def test_malformed_or_failed_proposal_is_not_retained(proposal):
    client = FakeClient()
    client.proposals = [proposal]
    with pytest.raises(JointEvaluationError):
        run_prompt_stage(client, spec(), pair())


def test_underpowered_kernel_result_cannot_replace_incumbent(monkeypatch):
    incumbent = pair()
    monkeypatch.setattr(
        "fusion_trainer.joint.prompt_stage.evolve_prompt",
        lambda **kwargs: {
            "final_prompt": "Unproven replacement",
            "keeps": 1,
            "rounds": [
                {
                    "kept": True,
                    "verdict": "keep",
                    "verdict_class": "reject",
                    "underpowered": True,
                }
            ],
        },
    )
    with pytest.raises(JointEvaluationError, match="underpowered"):
        run_prompt_stage(FakeClient(), spec(), incumbent)


def test_scorer_failure_rejects_instead_of_excluding_fixture():
    class FailingClient(FakeClient):
        def chat_completions(self, *args, **kwargs):
            if not args[1][0]["content"].startswith("Propose"):
                raise RuntimeError("rollout failed")
            return super().chat_completions(*args, **kwargs)

    client = FailingClient()
    client.proposals = [[json.dumps({"prompt": "Return only the integer."})]]
    with pytest.raises(JointEvaluationError):
        run_prompt_stage(client, spec(), pair())
