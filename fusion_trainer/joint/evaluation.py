from __future__ import annotations

import logging
from typing import Any

from ..promotion import category_anchor_check, gate_promotion_continuous
from ..rlsl.sandbox import reward_completion

logger = logging.getLogger(__name__)


class JointEvaluationError(RuntimeError):
    pass


class JointEvaluator:
    def __init__(self, client: Any, spec: dict, *, max_tokens: int | None = None):
        self.client = client
        self.spec = spec
        self.max_tokens = (
            spec["evaluation"]["max_tokens"] if max_tokens is None else max_tokens
        )

    def score_pair(self, prompt: str, adapter_path: str, fixtures: list[dict]) -> dict:
        if not prompt.strip():
            raise JointEvaluationError("joint evaluation prompt is empty")
        scores: list[float] = []
        completions: list[str] = []
        by_domain: dict[str, list[float]] = {}
        for fixture in fixtures:
            completion = self._completion(prompt, adapter_path, fixture)
            completions.append(completion)
            try:
                score = float(reward_completion(fixture, completion, mode="math"))
            except Exception as exc:
                raise JointEvaluationError(
                    f"scorer failed for fixture {fixture['id']}: {exc}"
                ) from exc
            if score not in (0.0, 0.8, 1.0):
                raise JointEvaluationError(
                    f"scorer returned unexpected math reward {score} for {fixture['id']}"
                )
            scores.append(score)
            by_domain.setdefault(fixture["domain"], []).append(score)
        logger.info(
            "Scored joint pair fixtures=%d adapter=%s mean=%.6f",
            len(fixtures),
            adapter_path or "base",
            sum(scores) / len(scores) if scores else 0.0,
        )
        return {
            "scores": scores,
            "completions": completions,
            "by_domain": {
                domain: sum(values) / len(values)
                for domain, values in by_domain.items()
            },
        }

    def _completion(self, prompt: str, adapter_path: str, fixture: dict) -> str:
        settings = self.spec["evaluation"]
        try:
            completions = self.client.chat_completions(
                self.spec["base_model"],
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": fixture["question"]},
                ],
                n=1,
                temperature=settings["temperature"],
                top_p=settings["top_p"],
                max_tokens=self.max_tokens,
                adapter_path=adapter_path,
            )
        except Exception as exc:
            raise JointEvaluationError(
                f"inference failed for fixture {fixture['id']}: {exc}"
            ) from exc
        if (
            not isinstance(completions, list)
            or len(completions) != 1
            or not isinstance(completions[0], str)
            or not completions[0].strip()
        ):
            raise JointEvaluationError(
                f"fixture {fixture['id']} requires exactly one nonempty completion"
            )
        return completions[0]

    def evaluate_round(
        self, incumbent: dict, candidate: dict, anchor_levels: dict
    ) -> dict:
        joint_incumbent = self.score_pair(
            incumbent["prompt"], incumbent["adapter_path"], self.spec["joint_select"]
        )
        joint_candidate = self.score_pair(
            candidate["prompt"], candidate["adapter_path"], self.spec["joint_select"]
        )
        anchor_incumbent = self.score_pair(
            incumbent["prompt"], incumbent["adapter_path"], self.spec["anchor"]
        )
        anchor_candidate = self.score_pair(
            candidate["prompt"], candidate["adapter_path"], self.spec["anchor"]
        )
        settings = self.spec["evaluation"]
        gate = gate_promotion_continuous(
            joint_incumbent["scores"],
            joint_candidate["scores"],
            alpha=settings["alpha"],
            seed=settings["permutation_seed"],
            min_n=settings["min_n"],
            anchor_levels=anchor_levels,
            candidate_by_domain=anchor_candidate["by_domain"],
            anchor_tol=settings["anchor_tol"],
        )
        anchor = category_anchor_check(
            anchor_levels,
            anchor_candidate["by_domain"],
            anchor_tol=settings["anchor_tol"],
        )
        promoted = gate["promoted"]
        decision = "promote" if promoted else "reject"
        result = {
            "fixture_ids": [item["id"] for item in self.spec["joint_select"]],
            "incumbent": joint_incumbent,
            "candidate": joint_candidate,
            "incumbent_anchor": anchor_incumbent,
            "candidate_anchor": anchor_candidate,
            "anchor_levels": dict(anchor_levels),
            "anchor": anchor,
            "gate": gate,
            "p": gate.get("p"),
            "delta": gate.get("delta"),
            "decision": decision,
            "promoted": promoted,
        }
        logger.info(
            "Joint gate decision=%s delta=%s p=%s anchor=%s reason=%s",
            decision,
            gate.get("delta"),
            gate.get("p"),
            anchor["passed"],
            gate["reason"],
        )
        return result
