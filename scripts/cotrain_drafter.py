# SPDX-License-Identifier: Apache-2.0
# Inkling-2 drafter co-train (M-S1 dataflow step 2): online gradient
# replay of the markov chain against harvested trajectories.
#
# Phase v1 design:
#   - Target model is FROZEN; gradients flow only into the markov head
#     (markov_w1 + rnn_proj). The folded lm-head projection and draft
#     hidden path are untouched, so serving behavior outside the chain
#     stays bit-identical.
#   - Each epoch replays harvested streams through the real generator
#     path (target prefill + eager chain), teacher-forcing the chain
#     toward the verify picks: proposed token i of a cycle should match
#     the committed continuation token at that slot.
#   - Gate (pre-registered, M-S1): diverse accept >= 4/7 bucketed by
#     profile, measured on held-out prompts after reload-verify.
#
# Usage:
#   python scripts/cotrain_drafter.py --snapshot <dir> \
#       --trajectories <dir>/trajectories.jsonl --epochs 1 --lr 1e-4

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

logger = logging.getLogger("cotrain_drafter")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", required=True)
    p.add_argument("--trajectories", required=True)
    p.add_argument("--out", default="cotrain_out")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--max-streams", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument(
        "--bonus-only",
        action="store_true",
        help="train only the bonus slot (the position the chain got "
        "wrong); accepted-prefix slots reinforce existing behavior and "
        "perturb calibration on out-of-distribution buckets",
    )
    return p.parse_args(argv)


def load_streams(path, max_streams):
    streams = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("n_cycles", 0) <= 0:
                continue
            streams.append(rec)
            if max_streams and len(streams) >= max_streams:
                break
    logger.info("loaded %d trajectory streams from %s", len(streams), path)
    return streams


def build_model(snapshot):
    import fusion_mlx  # noqa: F401
    from fusion_mlx.utils.model_loading import maybe_apply_pre_load_patches
    from mlx_lm import load

    maybe_apply_pre_load_patches(snapshot, for_vlm=False)
    from fusion_mlx.patches.inkling2 import omlx_backend_active

    model, tokenizer = load(snapshot, trust_remote_code=False)
    assert omlx_backend_active(), "inkling2 omlx backend did not activate"
    from fusion_mlx.patches.inkling2.omlx_impl.dspark import (
        load_inkling2_dspark_model as _load_omlx_dspark,
    )
    from fusion_mlx.speculative.inkling2.omlx_generator import Inkling2OmlxGenerator

    draft = _load_omlx_dspark(snapshot)
    draft.bind(model)
    gen = Inkling2OmlxGenerator(model, tokenizer, draft)
    return gen, tokenizer


def train(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    streams = load_streams(args.trajectories, args.max_streams)
    if not streams:
        logger.error("no trainable streams; aborting")
        return 1
    gen, tokenizer = build_model(args.snapshot)
    from fusion_mlx.speculative.inkling2.cotrain_replay import replay_stream_grads

    mk = gen.draft.markov_head
    import mlx.core as mx
    from mlx.optimizers import Adam

    def flat_params(tree, prefix=""):
        out = {}
        for k, v in tree.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.update(flat_params(v, key))
            elif isinstance(v, (list, tuple)):
                for i, item in enumerate(v):
                    out[f"{key}.{i}"] = item
            else:
                out[key] = v
        return out

    opt = Adam(learning_rate=args.lr)
    t0 = time.perf_counter()
    step = 0
    losses = []
    for epoch in range(args.epochs):
        for idx, stream in enumerate(streams):
            stats = replay_stream_grads(gen, stream, opt, bonus_only=args.bonus_only)
            if stats is None:
                continue
            losses.append(stats["loss"])
            step += 1
            if step % args.log_every == 0:
                mean = sum(losses[-args.log_every :]) / len(losses[-args.log_every :])
                logger.info(
                    "epoch=%d stream=%d/%d loss=%.4f accept=%.3f wall=%.1fs",
                    epoch,
                    idx + 1,
                    len(streams),
                    mean,
                    stats["accept"],
                    time.perf_counter() - t0,
                )
    import os

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "markov_head.safetensors")
    # Snapshot AFTER training: opt.update rebinds fresh arrays into the
    # module tree, so a pre-training snapshot would save stale weights.
    trainable = flat_params(mk.parameters())
    mx.save_safetensors(out_path, dict(trainable))
    logger.info("saved markov head to %s (steps=%d)", out_path, step)
    return 0


if __name__ == "__main__":
    sys.exit(train())
