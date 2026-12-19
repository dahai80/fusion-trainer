from __future__ import annotations

import json
import logging
from typing import Any

from fusion_harness.prompt_evolution import evolve_prompt

from .evaluation import JointEvaluationError, JointEvaluator

logger = logging.getLogger(__name__)

_PROPOSER_SYSTEM = (
    "Propose a complete replacement system prompt for deterministic arithmetic "
    "answers. Return only one JSON object with a nonempty prompt string. Preserve "
    "the requirement to return only the final integer; do not include task answers."
)


class PromptStage:
    def __init__(self, client: Any, spec: dict, incumbent: dict):
        self.client = client
        self.spec = spec
        self.incumbent = incumbent
        self.adapter_path = incumbent["adapter_path"]
        self.settings = spec["prompt"]
        self.evaluator = JointEvaluator(
            client, spec, max_tokens=self.settings["scorer_max_tokens"]
        )
        self._evidence: dict[str, list[str]] = {}

    def score(self, prompt: str, fixture: dict) -> float:
        result = self.evaluator.score_pair(prompt, self.adapter_path, [fixture])
        score = result["scores"][0]
        if score < 1.0:
            self._evidence[prompt] = [
                *self._evidence.get(prompt, []),
                (
                    f"{fixture['id']}: incorrect completion "
                    f"{result['completions'][0][:240]!r}"
                ),
            ]
        return score

    def failures(self, prompt: str, fixtures: list[dict]) -> list[str]:
        return self._evidence.get(prompt, [])[:16]

    def propose(self, incumbent: str, failures: list[str], lessons: str) -> dict:
        user = {
            "incumbent_prompt": incumbent,
            "failure_evidence": failures[:16],
            "lessons": lessons[:2000],
        }
        try:
            completions = self.client.chat_completions(
                self.spec["base_model"],
                [
                    {"role": "system", "content": _PROPOSER_SYSTEM},
                    {"role": "user", "content": json.dumps(user)},
                ],
                n=1,
                temperature=self.settings["temperature"],
                top_p=self.settings["top_p"],
                max_tokens=self.settings["proposer_max_tokens"],
                adapter_path=self.adapter_path,
            )
        except Exception as exc:
            raise JointEvaluationError(f"prompt proposal failed: {exc}") from exc
        if len(completions) != 1 or not isinstance(completions[0], str):
            raise JointEvaluationError(
                "prompt proposal requires exactly one completion"
            )
        try:
            proposal = json.loads(completions[0])
        except json.JSONDecodeError as exc:
            raise JointEvaluationError(f"prompt proposal is not JSON: {exc}") from exc
        if not isinstance(proposal, dict):
            raise JointEvaluationError("prompt proposal must be a JSON object")
        prompt = proposal.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise JointEvaluationError("prompt proposal has no nonempty prompt")
        return {**proposal, "prompt": prompt.strip()}


def run_prompt_stage(client: Any, spec: dict, incumbent: dict) -> dict:
    stage = PromptStage(client, spec, incumbent)
    logger.info(
        "Starting adapter-bound prompt stage adapter=%s fixtures=%d",
        stage.adapter_path or "base",
        len(spec["prompt_train"]),
    )
    result = evolve_prompt(
        incumbent=incumbent["prompt"],
        fixtures=spec["prompt_train"],
        propose=stage.propose,
        score_fn=stage.score,
        failure_fn=stage.failures,
        rounds=spec["prompt"]["rounds"],
        trials=spec["prompt"]["trials"],
        seed=spec["seed"],
        alpha=spec["evaluation"]["alpha"],
        scorer_retries=0,
        anchor="record",
        anchor_tol=spec["evaluation"]["anchor_tol"],
        min_pairs=spec["prompt"]["min_pairs"],
    )
    if not result["final_prompt"].strip():
        raise JointEvaluationError("prompt kernel returned an empty prompt")
    result["prompt"] = result["final_prompt"]
    if (
        any(verdict.get("underpowered") for verdict in result.get("rounds", []))
        and result["prompt"] != incumbent["prompt"]
    ):
        raise JointEvaluationError(
            "underpowered prompt candidate replaced the incumbent"
        )
    if result["keeps"] == 0 and result["prompt"] != incumbent["prompt"]:
        raise JointEvaluationError("unkept prompt candidate replaced the incumbent")
    if result["keeps"] == 0:
        result["retained_reason"] = "kernel kept no candidate"
    else:
        result["retained_reason"] = ""
    result["adapter_path"] = stage.adapter_path
    logger.info(
        "Prompt stage keeps=%d retained_reason=%s",
        result["keeps"],
        result["retained_reason"] or "none",
    )
    return result
