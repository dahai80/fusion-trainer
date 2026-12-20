"""On-policy distillation (issue #145, Tinker recipe).

Student samples rollouts on-policy on prompt-only data; the teacher scores
the STUDENT's own tokens via the engine's /v1/score endpoint (per-token
logprobs, fusion-mlx#1779); the most teacher-endorsed rollouts are staged
as SFT rows (mask_prompt trains the student on its own teacher-approved
tokens). No correctness/format reward — teacher endorsement is the only
supervision, which is the Tinker on-policy distillation shape realized as
reward-filtered SFT on the existing RFT loop.

Honest scope note: exact per-token KL loss (Tinker's kl_penalty_coef)
needs per-token loss weighting inside the engine's SFT job — no such
surface exists upstream yet (filed fusion-mlx issue). Selection-based
distillation is the trainer-side equivalent that pure HTTP delegation
supports today; the teacher_score reward plugin carries the token-level
teacher signal (exp of geometric-mean per-token logprob).

Multi-turn agent-trajectory variant (Tinker harbor recipe) is a follow-up.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .config import RLSLConfig, TrainerConfig
from .rlsl.grpo import GRPOTrainer

logger = logging.getLogger(__name__)


def load_prompts(path: str | Path) -> list[str]:
    """Read a prompts jsonl: {"prompt": str} rows or plain text lines.

    Blank lines skipped; rows without a non-empty prompt fail loud — a
    silently dropped prompt would silently shrink the distillation set.
    """
    prompts: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                row = line
            if isinstance(row, dict):
                text = str(row.get("prompt", "") or "")
            else:
                text = str(row)
            if not text.strip():
                raise ValueError(f"prompts file {path} line {lineno}: empty prompt")
            prompts.append(text)
    logger.info("loaded %d prompts from %s", len(prompts), path)
    return prompts


def build_distill_samples(
    prompts: list[str],
    teacher_model: str,
) -> list[dict[str, Any]]:
    """Build on-policy distillation samples: prompt + teacher_score reward.

    Each sample: {"prompt", "reward": {"plugin": "teacher_score",
    "args": {"model": teacher_model}}}. The RFT loop samples G completions
    per prompt and scores them under the teacher; top-k selection keeps the
    most teacher-endorsed student rollouts for the SFT stage.
    """
    if not teacher_model:
        raise ValueError("on-policy distillation needs a teacher model id")
    samples: list[dict[str, Any]] = []
    for prompt in prompts:
        if not str(prompt).strip():
            raise ValueError("empty prompt in distillation set")
        samples.append(
            {
                "prompt": str(prompt),
                "reward": {
                    "plugin": "teacher_score",
                    "args": {"model": teacher_model},
                },
            }
        )
    logger.info(
        "distill samples built: %d prompts, teacher=%s", len(samples), teacher_model
    )
    return samples


class OnPolicyDistiller:
    """Thin delegate: teacher-scored on-policy SFT over the RFT loop.

    Reuses GRPOTrainer's rft backend end to end (sampling, scoring, top-k,
    SFT staging + job submission, experiment logging). Distillation pins
    the method shape: temperature 1.0 on-policy sampling, teacher_score
    reward, no sandbox. Config surface stays RLSLConfig — consistent with
    the GRPO/DPO experiment configs (issue #145 constraint 3).
    """

    def __init__(self, config: TrainerConfig):
        self.config = config
        rlsl = config.rlsl
        if not rlsl.teacher_model:
            raise ValueError(
                "on-policy distillation needs rlsl.teacher_model set "
                "(the scoring teacher; student is sft.model)"
            )
        if rlsl.sandbox_mode not in ("auto", ""):
            raise ValueError(
                f"distillation uses the teacher_score plugin; sandbox_mode="
                f"{rlsl.sandbox_mode!r} would bypass it — use 'auto'"
            )
        self._student = config.sft.model
        if not self._student:
            raise ValueError("distillation needs sft.model (the student model id)")

    def train(self, prompts: list[str]) -> dict[str, Any]:
        """Run the distillation loop; returns the GRPOTrainer summary."""
        rlsl = RLSLConfig(
            method="grpo",
            grpo_backend=self.config.rlsl.grpo_backend or "rft",
            request_timeout=float(self.config.rlsl.request_timeout),
            on_rollout_failure=self.config.rlsl.on_rollout_failure,
            sandbox_mode="auto",
            teacher_model=self.config.rlsl.teacher_model,
            group_size=max(2, int(self.config.rlsl.group_size)),
            reward_top_k=max(1, int(self.config.rlsl.reward_top_k)),
            grpo_iterations=max(1, int(self.config.rlsl.grpo_iterations)),
            temperature=1.0,  # on-policy sampling, Tinker recipe
            response_length=int(self.config.rlsl.response_length),
            learning_rate=float(self.config.rlsl.learning_rate),
            run_name=self.config.rlsl.run_name or "distill_onpolicy",
        )
        tc = TrainerConfig(
            dataset=self.config.dataset,
            sft=self.config.sft,
            rlsl=rlsl,
            mlx_port=self.config.mlx_port,
            cache_path=self.config.cache_path,
        )
        samples = build_distill_samples(prompts, rlsl.teacher_model)
        logger.info(
            "on-policy distillation start: student=%s teacher=%s prompts=%d "
            "g=%d top_k=%d iters=%d",
            self._student,
            rlsl.teacher_model,
            len(samples),
            rlsl.group_size,
            rlsl.reward_top_k,
            rlsl.grpo_iterations,
        )
        return GRPOTrainer(tc).train(samples)
