"""Durable run record for delegated fine-tune jobs (#196).

Single machine-readable JSON per run directory (run_record.json) capturing
launch, progress, terminal outcome and adapter evidence with UTC timestamps.
Every terminal path (success, engine failure, process interruption, engine
restart/cancel) must write an explicit non-running terminal status. A run
record left at "running" is incomplete evidence, never success.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TERMINAL_SUCCESS = "completed"
TERMINAL_FAILURES = {
    "failed",
    "interrupted",
    "cancelled",
    "error",
    "timeout",
    "incomplete",
}
TERMINAL_STATES = {TERMINAL_SUCCESS, *TERMINAL_FAILURES}
NON_SUCCESS_EXIT = 1


def utc_iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


class RunRecord:
    """Append-only durable run record persisted after every event."""

    def __init__(self, output_dir: Path | str):
        self._path = Path(output_dir) / "run_record.json"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, Any] = {}
        if self._path.exists():
            try:
                self.data = json.loads(self._path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("run record reload failed (%s): %s", self._path, exc)
                self.data = {}
        self.data.setdefault("schema_version", 1)
        self.data.setdefault("events", [])

    def start(self, *, model: str, job_id: str = "", adapter_name: str = "") -> None:
        now = utc_iso()
        self.data.update(
            {
                "model": model,
                "adapter_name": adapter_name,
                "status": "running",
                "engine_job_id": job_id,
                "launched_at": self.data.get("launched_at") or now,
                "updated_at": now,
            }
        )
        self._append("launch", job_id=job_id)
        self.save()

    def progress(
        self, *, step: int, job_id: str = "", engine: dict[str, Any] | None = None
    ) -> None:
        self.data["step"] = step
        self.data["updated_at"] = utc_iso()
        if engine:
            self.data["last_seen_engine_status"] = engine.get("status", "")
            self.data["last_seen_engine_job"] = {
                k: engine.get(k) for k in ("job_id", "status", "step", "error")
            }
        self._append("progress", job_id=job_id, step=step)
        self.save()

    def terminal(
        self,
        status: str,
        *,
        job_id: str = "",
        error: str = "",
        engine_response: dict[str, Any] | None = None,
        detail: str = "",
    ) -> None:
        if status not in TERMINAL_STATES:
            logger.error("refusing non-terminal status %r in terminal()", status)
            status = "error"
            error = error or f"invalid terminal status requested: {status}"
        now = utc_iso()
        self.data.update(
            {
                "status": status,
                "updated_at": now,
                "finished_at": now,
                "error": error,
                "engine_job_id": job_id or self.data.get("engine_job_id", ""),
            }
        )
        if engine_response is not None:
            self.data["engine_response"] = {
                k: engine_response.get(k)
                for k in ("job_id", "status", "step", "error", "adapter_path")
            }
        if detail:
            self.data["detail"] = detail
        self._append("terminal", job_id=job_id, status=status, error=error)
        self.save()

    def attach_adapter_evidence(self, evidence: dict[str, Any]) -> None:
        self.data["adapter_evidence"] = evidence
        self.data["updated_at"] = utc_iso()
        self.save()

    def save(self) -> None:
        tmp = self._path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2))
            os.replace(tmp, self._path)
        except OSError as exc:
            logger.warning("run record persist failed: %s", exc)

    def _append(self, kind: str, **fields: Any) -> None:
        self.data["events"].append({"ts": utc_iso(), "kind": kind, **fields})


def verify_adapter_evidence(
    adapter_dir: Path | str,
    *,
    expected_files: tuple[str, ...] = ("adapters.safetensors",),
) -> dict[str, Any]:
    """Weights + manifest must exist before completion may be reported.

    adapter_config.json alone is an incomplete snapshot, not proof of
    training success. Returns {ok, missing, empty_files, dir}.
    """
    d = Path(adapter_dir)
    missing: list[str] = []
    empty: list[str] = []
    for name in expected_files:
        f = d / name
        if not f.exists():
            missing.append(name)
        elif f.stat().st_size == 0:
            empty.append(name)
    ok = not missing and not empty
    evidence = {"ok": ok, "dir": str(d), "missing": missing, "empty_files": empty}
    if not ok:
        logger.warning(
            "adapter evidence incomplete dir=%s missing=%s empty=%s",
            d,
            missing,
            empty,
        )
    else:
        logger.info("adapter evidence verified: %s", d)
    return evidence


def reconcile_with_engine(
    record: RunRecord,
    engine_job: dict[str, Any] | None,
    *,
    engine_error: str = "",
) -> dict[str, Any]:
    """Reconcile a stale local 'running' marker against engine truth.

    Never trusts a local running marker. Empty/missing engine evidence is
    reported as missing evidence, not success. Returns the updated data
    dict; writes a terminal status when the engine says the job is gone.
    """
    local_status = record.data.get("status", "")
    if local_status in TERMINAL_STATES:
        return record.data
    job_id = record.data.get("engine_job_id", "")
    if engine_job is None:
        record.terminal(
            "interrupted",
            job_id=job_id,
            error=engine_error or "engine job not found during reconciliation",
            detail="reconciled: local running marker stale; engine has no such job",
        )
        logger.warning(
            "reconcile: stale running job %s -> interrupted (engine missing: %s)",
            job_id,
            engine_error or "not found",
        )
        return record.data
    engine_status = engine_job.get("status", "")
    if engine_status in TERMINAL_STATES:
        record.terminal(
            engine_status if engine_status in TERMINAL_FAILURES else TERMINAL_SUCCESS,
            job_id=job_id,
            error=engine_job.get("error", "") or "",
            engine_response=engine_job,
            detail="reconciled from engine terminal state",
        )
    else:
        record.data["last_seen_engine_status"] = engine_status
        record.data["updated_at"] = utc_iso()
        record.save()
    return record.data


def is_success(record_data: dict[str, Any]) -> bool:
    """Completion requires terminal success AND verified adapter evidence."""
    if record_data.get("status") != TERMINAL_SUCCESS:
        return False
    evidence = record_data.get("adapter_evidence") or {}
    return bool(evidence.get("ok"))


def load_run_record(output_dir: Path | str) -> dict[str, Any] | None:
    p = Path(output_dir) / "run_record.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("run record load failed (%s): %s", p, exc)
        return None
