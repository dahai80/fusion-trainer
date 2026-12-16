"""Chunked-logprob GRPO kernel tests (digest res_2026-12-14 item 7)."""

import math

import pytest

from fusion_trainer.rlsl.grpo_kernel import (
    ChunkedLogprobAccumulator,
    clipped_surrogate_loss,
    group_relative_advantages,
)


def test_advantages_zero_variance():
    assert group_relative_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]


def test_advantages_symmetric():
    a = group_relative_advantages([1.0, 2.0, 3.0])
    assert a[0] == pytest.approx(-1.224744871391589)
    assert a[1] == pytest.approx(0.0)
    assert a[2] == pytest.approx(1.224744871391589)


def test_advantages_empty():
    assert group_relative_advantages([]) == []


def test_clipped_loss_ratio_one():
    loss = clipped_surrogate_loss([0.0, 0.0], [0.0, 0.0], [1.0, -1.0])
    assert loss == pytest.approx(0.0)


def test_clipped_loss_positive_advantage():
    loss = clipped_surrogate_loss([0.1], [0.0], [1.0])
    assert loss == pytest.approx(-math.exp(0.1))


def test_clipped_loss_negative_advantage():
    loss = clipped_surrogate_loss([0.1], [0.0], [-1.0])
    assert loss == pytest.approx(math.exp(0.1))


def test_clipped_loss_clips_ratio():
    loss = clipped_surrogate_loss([1.0], [0.0], [1.0])
    assert loss == pytest.approx(-1.2)


def test_clipped_loss_empty():
    assert clipped_surrogate_loss([], [], []) == 0.0


def test_chunked_accumulator_basic():
    acc = ChunkedLogprobAccumulator(chunk_size=3)
    for v in [-0.1, -0.2, -0.3, -0.4, -0.5]:
        acc.add(v)
    out = acc.finalize()
    assert out["count"] == 5
    assert out["sum"] == pytest.approx(-1.5)
    assert out["mean"] == pytest.approx(-0.3)
    assert out["chunks"] == 2


def test_chunked_accumulator_empty():
    acc = ChunkedLogprobAccumulator(chunk_size=4)
    out = acc.finalize()
    assert out["count"] == 0
    assert out["sum"] == 0.0
    assert out["mean"] == 0.0


def test_chunked_accumulator_memory_bound():
    acc = ChunkedLogprobAccumulator(chunk_size=256)
    assert acc.memory_bound == 512


def test_chunked_accumulator_flush_on_finalize():
    acc = ChunkedLogprobAccumulator(chunk_size=2)
    acc.add(-0.1)
    out = acc.finalize()
    assert out["chunks"] == 1
