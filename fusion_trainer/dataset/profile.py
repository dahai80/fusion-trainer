# Dataset token-length profiler (M1 deliverable: pre-submit data-side OOM guard).
# Deterministic char/4 token approximation (Rule 5 — no model/tokenizer routing);
# the estimate is deliberately conservative and logged as such. Scans JSONL rows
# and reports P50/P95/P99/Max plus the over-length ratio that silently blows up
# activation memory when a 1% long tail is left untruncated.

from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4.0
_TEXT_KEYS = (
    "text",
    "prompt",
    "response",
    "completion",
    "answer",
    "instruction",
    "output",
)


def _row_tokens(row: dict[str, Any]) -> int:
    chars = 0
    messages = row.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content")
                if isinstance(content, str):
                    chars += len(content)
    if not chars:
        for key in _TEXT_KEYS:
            val = row.get(key)
            if isinstance(val, str):
                chars += len(val)
            elif isinstance(val, list):
                chars += sum(len(v) for v in val if isinstance(v, str))
    if not chars:
        chars = len(json.dumps(row, ensure_ascii=False))
    return int(chars / CHARS_PER_TOKEN)


def _percentile(sorted_vals: list[int], pct: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, round(pct / 100.0 * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def profile_dataset(path: str, max_seq_length: int = 4096) -> dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"dataset not found: {path}")
    lengths: list[int] = []
    bad_rows = 0
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad_rows += 1
                logger.warning("profile: skipping malformed JSONL line %d", line_no)
                continue
            if not isinstance(row, dict):
                bad_rows += 1
                continue
            lengths.append(_row_tokens(row))
    if not lengths:
        raise ValueError(f"no usable rows in dataset: {path}")
    lengths.sort()
    total = len(lengths)
    over = [n for n in lengths if n > max_seq_length]
    result = {
        "path": path,
        "rows": total,
        "malformed_rows": bad_rows,
        "est_chars_per_token": CHARS_PER_TOKEN,
        "p50": _percentile(lengths, 50),
        "p95": _percentile(lengths, 95),
        "p99": _percentile(lengths, 99),
        "max": lengths[-1],
        "max_seq_length": max_seq_length,
        "over_length_rows": len(over),
        "over_length_ratio": round(len(over) / total, 4),
    }
    if over:
        result["suggestions"] = [
            f"{len(over)} row(s) exceed max_seq_length={max_seq_length} estimated tokens "
            f"(max {lengths[-1]}); truncate or bucket before training — a 1% long tail "
            "multiplies activation memory for the whole batch"
        ]
        logger.warning(
            "profile: %d/%d rows exceed max_seq_length=%d (max=%d) — %s",
            len(over),
            total,
            max_seq_length,
            lengths[-1],
            result["suggestions"][0],
        )
    else:
        result["suggestions"] = []
    logger.info(
        "profile: %s rows=%d p50=%d p95=%d p99=%d max=%d over_length=%d",
        path,
        total,
        result["p50"],
        result["p95"],
        result["p99"],
        result["max"],
        len(over),
    )
    return result
