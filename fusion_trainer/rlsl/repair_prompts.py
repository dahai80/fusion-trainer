"""Build turn-2 repair prompts from rollout capture JSONL (trainer#154).

Two-phase offline repair curriculum: failed rollouts from a previous GRPO
run (PR#151 capture rows with error_detail) become new GRPO prompt samples
whose prompt embeds the task + prior attempt + verbatim execution error.
The engine takes a static prompt list, so the repair round is an ordinary
GRPO job — zero engine changes.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_FIX_INSTRUCTION = (
    "Your previous attempt failed. Fix the ops.\n"
    'Output rules unchanged: reply with ONE single JSON object {"ops": [...]}, '
    "no explanation, no thinking blocks. Start your reply with { and end with }."
)


def build_repair_prompts(
    capture_path: str | Path,
    samples: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Turn failed rollouts into repair-prompt samples.

    Join capture rows to the original samples via prompt_key (sha1 of the
    prompt, first 16 hex — same key the reward server indexes). A row
    qualifies when it parsed (parsed_ok is True) but scored below 1.0 with
    a non-empty error_detail. Multiple failures of the same task collapse
    to the most recent row (highest seq). Unparseable rows (parsed_ok
    False) are parse failures, not repair material — skipped.
    """
    from fusion_trainer.rlsl.reward_server import _prompt_key

    by_key = {_prompt_key(str(s.get("prompt", ""))): s for s in samples}
    latest: dict[str, dict[str, Any]] = {}
    rows = 0
    with open(capture_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows += 1
            key = str(row.get("prompt_key", ""))
            if not key:
                continue
            latest[key] = row
    out: list[dict[str, Any]] = []
    for key, row in latest.items():
        sample = by_key.get(key)
        if sample is None:
            continue
        if row.get("parsed_ok") is not True:
            continue
        if float(row.get("reward", 0.0)) >= 1.0:
            continue
        completion = str(row.get("completion", "")).strip()
        detail = str(row.get("error_detail", "")).strip()
        if not completion or not detail:
            logger.warning(
                "repair-prompts: row key=%s lacks completion/error_detail "
                "(pre-#154 capture file?) — skipped",
                key,
            )
            continue
        prompt = (
            f"{sample.get('prompt', '')}\n\n"
            f"Your previous attempt:\n{completion}\n\n"
            f"Execution error:\n{detail}\n\n"
            f"{_FIX_INSTRUCTION}"
        )
        out.append(
            {
                "prompt": prompt,
                "task_id": sample.get("task_id", ""),
                "reward": sample.get("reward"),
            }
        )
        logger.info(
            "repair-prompts: built turn-2 prompt task=%s detail_chars=%d",
            sample.get("task_id", ""),
            len(detail),
        )
    logger.info("repair-prompts: %d capture rows -> %d repair samples", rows, len(out))
    return out
