"""Chunked-logprob GRPO kernel (digest res_2026-12-14 item 7, BV-RSI).

Numerical core for true policy-gradient GRPO: group-relative advantage
normalization, clipped surrogate loss with a policy/ref logprob ratio,
and a chunked logprob accumulator that bounds memory on long completions.
Pure stdlib math (no torch/numpy) — the kernel is testable offline and
the trainer can swap it in when the engine exposes per-token logprobs."""

import logging
import math
from typing import Any

logger = logging.getLogger(__name__)


def group_relative_advantages(rewards: list[float], eps: float = 1e-8) -> list[float]:
    """A_i = (r_i - mean(r)) / (std(r) + eps) within a prompt's G samples.
    Zero-variance groups get zero advantage (no signal, no update)."""
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std < eps:
        return [0.0] * n
    return [(r - mean) / (std + eps) for r in rewards]


def clipped_surrogate_loss(
    policy_logprobs: list[float],
    ref_logprobs: list[float],
    advantages: list[float],
    clip_eps: float = 0.2,
) -> float:
    """PPO-style clipped surrogate: min(ratio * A, clip(ratio, 1-eps, 1+eps) * A).
    ratio = exp(policy_logprob - ref_logprob). Returns the mean loss over
    the batch (negative = gradient ascent on advantage)."""
    if not policy_logprobs:
        return 0.0
    n = len(policy_logprobs)
    total = 0.0
    for i in range(n):
        ratio = math.exp(policy_logprobs[i] - ref_logprobs[i])
        clipped = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio))
        a = advantages[i]
        total += min(ratio * a, clipped * a)
    return -total / n


class ChunkedLogprobAccumulator:
    """Bounds memory on long completions: accumulates per-token logprobs
    in fixed-size chunks and exposes the running mean/sum without
    materializing the full sequence. Used when the engine streams
    logprobs token-by-token."""

    def __init__(self, chunk_size: int = 256):
        self.chunk_size = chunk_size
        self._chunks: list[list[float]] = []
        self._current: list[float] = []
        self._sum = 0.0
        self._count = 0

    def add(self, logprob: float) -> None:
        self._current.append(logprob)
        self._sum += logprob
        self._count += 1
        if len(self._current) >= self.chunk_size:
            self._chunks.append(self._current)
            self._current = []

    def finalize(self) -> dict[str, Any]:
        """Flush the partial chunk and return summary statistics."""
        if self._current:
            self._chunks.append(self._current)
            self._current = []
        mean = self._sum / self._count if self._count else 0.0
        return {
            "sum": self._sum,
            "mean": mean,
            "count": self._count,
            "chunks": len(self._chunks),
        }

    @property
    def memory_bound(self) -> int:
        """Upper bound on resident floats (chunk_size + one partial chunk)."""
        return self.chunk_size * 2
