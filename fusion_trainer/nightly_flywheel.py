"""NightlyFlywheel: lease-gated nightly SFT -> eval -> record round (#181).

Wrapper over existing bodies — no rebuild:
    dataset   dataset/eval_ingest (load_eval_export -> eval_records_to_sft)
    lease     lease.MemoryLeaseGuard (engine control plane /admin/api/memory/lease/*)
    training  scripts/run_sft.sh subprocess (preset-based, same as operators use)
    eval      caller-provided eval command (fusion-eval), must write summary.json
    gate      flywheel.record_round(--gate semantics, Wilson CI + ROI)
    canary    POST {gateway}/admin/api/canary/register — fail-soft: the
              gateway StickyCanaryRouter does not exist yet (upstream gap),
              so a missing endpoint logs a warning and never fails the round.

TRAINING_MODE env: "off" skips lease acquisition entirely (shared/dev hosts);
any other value acquires the lease and reacts to preemption by checkpointing
through the SFT script's own SIGTERM drain (issue #168 contract).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MIN_SFT_ROWS = 8
CANARY_REGISTER_PATH = "/admin/api/canary/register"
CANARY_TIMEOUT_S = 5.0


class NightlyFlywheelError(RuntimeError):
    pass


def _prepare_sft_dataset(results_dir: str, output_dir: Path) -> Path:
    from .dataset.eval_ingest import eval_records_to_sft, load_eval_export

    exports = sorted(Path(results_dir).glob("**/trajectories*.json"))
    if not exports:
        raise NightlyFlywheelError(
            f"no trajectories*.json export under {results_dir} — run fusion-eval first"
        )
    export = exports[-1]
    records, _sha = load_eval_export(export)
    rows = eval_records_to_sft(records)
    if len(rows) < MIN_SFT_ROWS:
        raise NightlyFlywheelError(
            f"only {len(rows)} SFT rows mined from {export} (< {MIN_SFT_ROWS}) — "
            "refusing to train on a thin nightly slice"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "nightly_sft.jsonl"
    with open(dataset_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info(
        "nightly: prepared %d SFT rows from %s -> %s",
        len(rows),
        export,
        dataset_path,
    )
    return dataset_path


def _acquire_lease(port: int, label: str) -> Any:
    from .lease import LeaseDeniedError, MemoryLeaseGuard  # noqa: F401

    if os.environ.get("TRAINING_MODE", "").strip().lower() == "off":
        logger.warning("nightly: TRAINING_MODE=off — skipping lease acquisition")
        return None
    lease_gb = float(os.environ.get("FUSION_TRAINER_LEASE_GB", "24") or 24)
    min_gb = float(os.environ.get("FUSION_TRAINER_LEASE_MIN_GB", "8") or 8)
    guard = MemoryLeaseGuard(
        mlx_url=f"http://localhost:{port}",
        job_id=f"nightly-{label}",
        requested_gb=lease_gb,
        min_gb=min_gb,
    )
    guard.__enter__()
    return guard


def _default_run_sft(
    model: str,
    dataset_path: Path,
    output_dir: Path,
    preset: str,
    port: int,
    lease: Any = None,
) -> dict[str, Any]:
    script = Path(__file__).resolve().parent.parent / "scripts" / "run_sft.sh"
    cmd = [
        "bash",
        str(script),
        "--model",
        model,
        "--dataset",
        str(dataset_path),
        "--preset",
        preset,
        "--output-dir",
        str(output_dir),
        "--mlx-port",
        str(port),
    ]
    logger.info("nightly: launching SFT: %s", " ".join(cmd))
    # Popen + lease poll loop instead of a blocking subprocess.run: lease
    # PREEMPT must terminate the SFT subprocess gracefully (the CLI drains
    # and releases its lease per the #168 contract) instead of blocking
    # through the whole 6h timeout while serving starves.
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    step = 0
    poll_interval = 5.0
    while proc.poll() is None:
        if lease is not None:
            lease.poll_gate(step, on_preempt=proc.terminate)
        step += 1
        time.sleep(poll_interval)
    stdout = proc.stdout.read() if proc.stdout else ""
    if proc.returncode != 0:
        tail = stdout[-2000:]
        raise NightlyFlywheelError(f"run_sft.sh exited {proc.returncode}: {tail}")
    return {"adapter_dir": str(output_dir), "stdout_tail": stdout[-1000:]}


def _default_run_eval(
    eval_command: str, model: str, summary_path: Path
) -> dict[str, Any]:
    cmd = eval_command.format(model=model, summary=str(summary_path))
    logger.info("nightly: launching eval: %s", cmd)
    proc = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, timeout=4 * 3600
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise NightlyFlywheelError(f"eval command exited {proc.returncode}: {tail}")
    return {"summary": str(summary_path)}


def _register_sticky_canary(
    gateway_url: str, adapter_path: str, traffic_share: float
) -> dict[str, Any]:
    import urllib.request

    payload = json.dumps(
        {"adapter": adapter_path, "traffic_share": traffic_share, "sticky": True}
    ).encode("utf-8")
    req = urllib.request.Request(
        gateway_url.rstrip("/") + CANARY_REGISTER_PATH,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=CANARY_TIMEOUT_S) as resp:
            body = json.loads(resp.read().decode("utf-8") or "{}")
        logger.info("nightly: canary registered at %s: %s", gateway_url, body)
        return {"registered": True, "response": body}
    except urllib.error.HTTPError as exc:
        logger.warning(
            "nightly: canary registration rejected (HTTP %d) — gateway "
            "StickyCanaryRouter may not be deployed yet; round continues "
            "without canary (upstream gap)",
            exc.code,
        )
        return {"registered": False, "reason": f"HTTP {exc.code}"}
    except Exception as exc:
        logger.warning(
            "nightly: canary registration failed (%s) — round continues without canary",
            exc,
        )
        return {"registered": False, "reason": str(exc)}


def run_nightly_round(
    *,
    model: str,
    results_dir: str,
    cache_path: str,
    output_dir: str,
    label: str,
    port: int = 11434,
    preset: str = "sft_7b_lora",
    eval_command: str = "",
    summary_path: str = "",
    gateway_url: str = "http://localhost:11432",
    traffic_share: float = 0.1,
    canary_verdict: str = "hold",
    require_roi: bool = False,
    roi_path: str = "",
    run_sft_fn: Callable[..., dict[str, Any]] | None = None,
    run_eval_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """One nightly round; returns {status, dataset, sft, eval, round, canary}."""
    out = Path(output_dir)
    dataset_path = _prepare_sft_dataset(results_dir, out)

    from .lease import LeaseDeniedError, LeasePreemptedError

    try:
        lease = _acquire_lease(port, label)
    except LeaseDeniedError as exc:
        logger.error(
            "nightly: lease denied — engine cannot grant %s; aborting round "
            "without training (never OOM-compete with serving): %s",
            os.environ.get("FUSION_TRAINER_LEASE_GB", "24"),
            exc,
        )
        return {
            "status": "lease_denied",
            "dataset": str(dataset_path),
            "round": None,
            "canary": None,
        }
    try:
        # Only the default runner knows about the lease — injected test
        # fakes keep the plain signature. Lease PREEMPT raises
        # LeasePreemptedError after terminating the SFT subprocess; the
        # round is recorded as revoked, never OOM-competing with serving.
        try:
            if run_sft_fn is not None:
                sft_result = run_sft_fn(
                    model=model,
                    dataset_path=dataset_path,
                    output_dir=out / "sft",
                    preset=preset,
                    port=port,
                )
            else:
                sft_result = _default_run_sft(
                    model=model,
                    dataset_path=dataset_path,
                    output_dir=out / "sft",
                    preset=preset,
                    port=port,
                    lease=lease,
                )
        except LeasePreemptedError as exc:
            logger.warning(
                "nightly: lease revoked mid-SFT — round aborted, serving "
                "keeps its memory: %s",
                exc,
            )
            return {
                "status": "aborted-lease-revoke",
                "dataset": str(dataset_path),
                "round": None,
                "canary": None,
                "reason": str(exc),
            }

        summary = Path(summary_path) if summary_path else out / "eval_summary.json"
        from .run_record import is_success, load_run_record

        nightly_record = load_run_record(out)
        if nightly_record is not None and not is_success(nightly_record):
            logger.error(
                "nightly: SFT terminal evidence incomplete (status=%s) — "
                "aborting round before eval/gate (#196)",
                nightly_record.get("status"),
            )
            return {
                "status": "incomplete",
                "dataset": str(dataset_path),
                "sft": sft_result,
                "eval": None,
                "round": None,
                "canary": None,
                "reason": "SFT terminal evidence incomplete (see run_record.json)",
            }
        if run_eval_fn is not None:
            eval_result = run_eval_fn(model=model, summary_path=summary)
        elif eval_command:
            eval_result = _default_run_eval(eval_command, model, summary)
        else:
            if not summary.is_file():
                raise NightlyFlywheelError(
                    f"no eval_command and summary not found at {summary}"
                )
            eval_result = {"summary": str(summary)}

        from .flywheel import record_round

        roi = None
        if roi_path:
            roi = json.loads(Path(roi_path).read_text(encoding="utf-8"))
        round_entry = record_round(
            cache_path,
            label=label,
            checkpoint=str(sft_result.get("adapter_dir", "")),
            summary_path=summary,
            dataset_path=str(dataset_path),
            gate=True,
            gate_mode="wilson",
            require_roi=require_roi,
            roi=roi,
        )
    finally:
        if lease is not None:
            with contextlib.suppress(Exception):
                lease.release()

    from .canary import apply_canary_verdict

    canary = apply_canary_verdict(
        gateway_url,
        model,
        str(sft_result.get("adapter_dir", "")),
        canary_verdict,
        traffic_share,
    )
    logger.info(
        "nightly: round %s complete — status=%s canary_registered=%s",
        label,
        round_entry.get("status"),
        canary.get("registered"),
    )
    return {
        "status": round_entry.get("status", "unknown"),
        "dataset": str(dataset_path),
        "sft": sft_result,
        "eval": eval_result,
        "round": round_entry,
        "canary": canary,
    }
