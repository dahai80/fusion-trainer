# SPDX-License-Identifier: Apache-2.0
# M-S1 gate harness: diverse accept >= 4/7 bucketed by profile, measured
# on held-out prompts after reload-verify. Runs two arms over the same
# prompt set: baseline (snapshot markov head) and cotrained (head
# weights swapped in from a cotrain_drafter.py safetensors output).
# Per-bucket mean accepted tokens per cycle is the metric; the gate
# passes when every bucket reaches 4/7 of depth in the cotrained arm.
#
# Usage:
#   python scripts/cotrain_gate.py --snapshot <dir> \
#       --head cotrain_out/markov_head.safetensors --out gate_out

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

logger = logging.getLogger("cotrain_gate")

GATE_FRACTION = 4.0 / 7.0

PROMPT_SETS = {
    "plain": [
        "Summarize the tradeoffs between local-first and cloud AI inference.",
        "Explain what a KV cache is and why it matters for token throughput.",
        "Write three bullet points about battery-friendly on-device models.",
    ],
    "think": [
        "Think step by step: if a decode step costs 18ms and accepts 4 of 7 draft tokens, what is the effective per-token cost?",
        "Reason carefully about why speculative decoding can fail on highly repetitive text, then give the fix.",
        "Consider an MTP head trained only on code. Why would its acceptance drop on prose? Walk through it.",
    ],
    "repeat": [
        "Repeat after me: ship it. " * 8,
        "count: one two three four five six seven one two three four five six seven "
        * 4,
    ],
    "code": [
        "Write a Python function that chunks a token list into blocks of 8 with an overlap of 1. Include a short test.",
        "Write a JSON schema for a spec-decode telemetry record with fields model, accepted, proposed, depth.",
    ],
    "tool": [
        '<tool_call>{"name": "read_file", "arguments": {"path": "/etc/hosts"}}</tool_call> Explain what this call does and what it returns.',
        "Given tool schema read_file(path) and list_dir(path), plan the calls needed to find the largest log file under /var/log.",
    ],
    "short": [
        "hi",
        "ok",
        "yes",
    ],
}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--out", default="gate_out")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--min-cycles", type=int, default=12)
    return p.parse_args(argv)


def build_gen(snapshot):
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
    return Inkling2OmlxGenerator(model, tokenizer, draft), tokenizer


def snapshot_head(mk):
    import mlx.core as mx

    saved = {}
    for k, v in mk.parameters().items():
        if isinstance(v, dict):
            saved[k] = {k2: mx.array(v2) for k2, v2 in v.items()}
        elif isinstance(v, list):
            saved[k] = [mx.array(v2) for v2 in v]
        else:
            saved[k] = mx.array(v)
    return saved


def restore_head(mk, saved):
    import mlx.core as mx

    cur = mk.parameters()
    merged = {}
    for k, v in cur.items():
        merged[k] = saved.get(k, v)
    mk.update(merged)
    mx.eval(mk.parameters())


def load_head_weights(mk, path):
    import mlx.core as mx

    loaded = mx.load(path)
    params = mk.parameters()
    flat = {}

    def index_tree(tree, prefix=""):
        for k, v in tree.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                index_tree(v, key)
            elif isinstance(v, list):
                for i, _ in enumerate(v):
                    flat[f"{key}.{i}"] = None
            else:
                flat[key] = None

    index_tree(params)
    missing = [k for k in flat if k not in loaded]
    if missing:
        raise SystemExit(f"head file missing keys: {missing[:5]}")
    mk.load_weights([(k, loaded[k]) for k in flat])
    logger.info("loaded cotrained head from %s (%d tensors)", path, len(flat))


def run_bucket(gen, tokenizer, prompts, max_new_tokens, min_cycles):
    accepts = []
    depths = []
    for prompt in prompts:
        ids = tokenizer.encode(prompt)
        gen.cycle_accepts = []
        gen.cycle_depths = []
        out = []
        for chunk in gen.stream_from_tokens(ids, max_new_tokens=max_new_tokens):
            out.extend(chunk)
        accepts.extend(gen.cycle_accepts)
        depths.extend(gen.cycle_depths)
    if len(accepts) < min_cycles:
        logger.warning("bucket under-sampled: %d cycles < %d", len(accepts), min_cycles)
    mean_m = sum(accepts) / max(1, len(accepts))
    mean_k = sum(depths) / max(1, len(depths))
    frac = mean_m / mean_k if mean_k else 0.0
    return {
        "n_cycles": len(accepts),
        "mean_accepted": round(mean_m, 3),
        "mean_depth": round(mean_k, 3),
        "accepted_fraction": round(frac, 4),
    }


def _reset_compile_cache(gen):
    # mx.compile bakes the markov head weight arrays into the graph as
    # constants and Inkling2OmlxGenerator caches one compiled fn per
    # depth (gen._step_fns). After any weight swap the cached fns would
    # keep proposing with the OLD weights, so drop the cache and let
    # each arm recompile against the arrays it should measure.
    gen._step_fns = {}


def train(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    gen, tokenizer = build_gen(args.snapshot)
    mk = gen.draft.markov_head
    baseline = snapshot_head(mk)

    results = {"baseline": {}, "cotrained": {}}
    load_head_weights(mk, args.head)
    cotrained = snapshot_head(mk)
    restore_head(mk, baseline)

    for arm, weights in (("baseline", baseline), ("cotrained", cotrained)):
        restore_head(mk, weights)
        _reset_compile_cache(gen)
        t0 = time.perf_counter()
        for bucket, prompts in PROMPT_SETS.items():
            stats = run_bucket(
                gen, tokenizer, prompts, args.max_new_tokens, args.min_cycles
            )
            results[arm][bucket] = stats
            logger.info("%s/%s: %s", arm, bucket, stats)
        logger.info("%s arm done in %.1fs", arm, time.perf_counter() - t0)

    verdict = {}
    for bucket in PROMPT_SETS:
        c = results["cotrained"].get(bucket, {})
        verdict[bucket] = c.get("accepted_fraction", 0.0) >= GATE_FRACTION
    results["gate_fraction"] = GATE_FRACTION
    results["verdict"] = verdict
    results["gate_pass"] = all(verdict.values())
    for bucket, ok in verdict.items():
        logger.info("GATE %s: %s", bucket, "PASS" if ok else "FAIL")
    logger.info("GATE: %s", "PASS" if results["gate_pass"] else "FAIL")

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "gate_report.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    logger.info("report written to %s", out_path)
    return 0 if results["gate_pass"] else 1


if __name__ == "__main__":
    sys.exit(train())
