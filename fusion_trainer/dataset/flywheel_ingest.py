# Flywheel trace ingest — consume the flywheel step-1 trace stream.
#
# The agent hosts (fusion-agent-studio, fusion-cowork) emit one run trace
# record per terminal run through the kernel TraceEmitter
# (~/.fusion/flywheel/<host>/traces/<day>.jsonl; deny/taint-bearing runs
# are routed to quarantine/ at write time and never reach this module).
# This module pairs each clean trace with its full trajectory file
# (kernel harness_trajectory schema, end record payload carries the
# messages) and produces rollout sink records compatible with
# rollout_ingest.py — the same records `rollouts-to-sft` / GRPO already
# consume — closing the flywheel loop: session end -> trace -> dataset.
#
# Cowork runs (emit v2) carry a minimal messages side (user task -> run
# result summary) directly in the trace record — those convert without
# trajectory pairing. Trace records without messages still try trajectory
# pairing (agent-studio style); if that fails they are counted as
# metadata-only and skipped for SFT/GRPO, still visible in the stats.

import json
import logging
import os
from pathlib import Path
from typing import Any

from .rollout_ingest import ROLLOUT_SCHEMA_VERSION

logger = logging.getLogger(__name__)

DEFAULT_FLYWHEEL_ROOTS = (
    "~/.fusion/flywheel/agent-studio",
    "~/.fusion/flywheel/cowork",
)
DEFAULT_TRAJECTORY_DIRS = ("~/.fusion/trajectories/agent-studio",)
CLEAN_STATUSES = {"completed", "success"}
DEFAULT_MODEL = os.environ.get("FUSION_MLX_MODEL", "")


class FlywheelIngestError(Exception):
    pass


def load_flywheel_traces(root: Path) -> list[dict[str, Any]]:
    traces_dir = root / "traces"
    if not traces_dir.is_dir():
        logger.info("no traces dir under %s — nothing ingested", root)
        return []
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    bad = 0
    for f in sorted(traces_dir.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                bad += 1
                logger.warning("skip flywheel trace line in %s: not JSON", f.name)
                continue
            if not isinstance(rec, dict):
                bad += 1
                continue
            run_id = str(rec.get("trace_id") or rec.get("run_id") or "")
            if not run_id or run_id in seen:
                continue
            seen.add(run_id)
            records.append(rec)
    if bad:
        logger.warning("skipped %d malformed flywheel trace lines", bad)
    logger.info("loaded %d flywheel traces from %s", len(records), root)
    return records


def find_trajectory(trace_id: str, traj_dirs: list[Path]) -> Path | None:
    for d in traj_dirs:
        if not d.is_dir():
            continue
        matches = sorted(d.glob(f"*_{trace_id}.jsonl"))
        if matches:
            return matches[-1]
    return None


def trajectory_to_rollout(traj_path: Path, source: str) -> dict[str, Any] | None:
    try:
        lines = [
            json.loads(line)
            for line in traj_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError) as e:
        logger.warning("unreadable trajectory %s: %s", traj_path, e)
        return None
    end = next((r for r in reversed(lines) if r.get("event") == "end"), None)
    if end is None:
        return None
    payload = end.get("payload") or {}
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    status = str(end.get("status") or payload.get("status") or "")
    signal = "task_success" if status in CLEAN_STATUSES else "error"
    return {
        "schema_version": ROLLOUT_SCHEMA_VERSION,
        "rollout_id": str(end.get("run_id") or traj_path.stem),
        "model": DEFAULT_MODEL,
        "messages": messages,
        "source": source,
        "outcome": {"signal": signal},
        "metadata": {
            "graph_name": payload.get("graph_name", ""),
            "session_id": payload.get("session_id", ""),
            "flywheel_status": status,
        },
    }


def trace_to_rollout(trace: dict[str, Any], source: str) -> dict[str, Any] | None:
    # v2 hosts (cowork emit v2) carry the messages side directly in the trace
    # record — no trajectory pairing needed. Status mapping matches
    # trajectory_to_rollout.
    messages = trace.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    status = str(trace.get("status") or "")
    return {
        "schema_version": ROLLOUT_SCHEMA_VERSION,
        "rollout_id": str(trace.get("trace_id") or trace.get("run_id") or ""),
        "model": DEFAULT_MODEL,
        "messages": messages,
        "source": source,
        "outcome": {"signal": "task_success" if status in CLEAN_STATUSES else "error"},
        "metadata": {
            "workflow_name": trace.get("workflow_name", ""),
            "terminal_class": trace.get("terminal_class", ""),
            "flywheel_status": status,
        },
    }


def build_flywheel_rollout_sink(
    out_path: Path,
    roots: list[Path] | None = None,
    traj_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    roots = roots or [Path(r).expanduser() for r in DEFAULT_FLYWHEEL_ROOTS]
    traj_dirs = traj_dirs or [Path(d).expanduser() for d in DEFAULT_TRAJECTORY_DIRS]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    metadata_only = 0
    unpaired = 0
    total = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for root in roots:
            source = f"flywheel:{root.name}"
            for trace in load_flywheel_traces(root):
                total += 1
                rec = trace_to_rollout(trace, source)
                if rec is not None:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
                    continue
                trace_id = str(trace.get("trace_id") or trace.get("run_id") or "")
                traj = find_trajectory(trace_id, traj_dirs)
                if traj is None:
                    unpaired += 1
                    logger.debug("no trajectory for trace %s", trace_id)
                    continue
                rec = trajectory_to_rollout(traj, source)
                if rec is None:
                    metadata_only += 1
                    continue
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
    logger.info(
        "flywheel sink: %d rollout records -> %s (traces=%d unpaired=%d "
        "metadata_only=%d)",
        written,
        out_path,
        total,
        unpaired,
        metadata_only,
    )
    if written == 0:
        raise FlywheelIngestError(
            f"no trainable rollout records produced from {roots} "
            f"(traces={total}, unpaired={unpaired}, metadata_only={metadata_only})"
        )
    return {
        "rollouts": written,
        "traces": total,
        "unpaired": unpaired,
        "metadata_only": metadata_only,
        "sink_path": str(out_path),
    }
