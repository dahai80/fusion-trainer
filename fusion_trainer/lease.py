# Memory Lease client guard: elastic co-tenancy contract between fusion-trainer
# and fusion-mlx (flywheel technical plan step 1). The trainer process acquires a
# GB lease from the engine control plane (/admin/api/memory/lease/* on :11434),
# clamps its own Metal memory to the granted budget, and reacts to engine
# directives (RUN / THROTTLE / SOFT_PAUSE / PREEMPT) at micro-step boundaries.
# The engine owns admission, cold-tier KV offload, idle-model eviction and lease
# recovery (ttl expiry + pid liveness probe); this module is the client half and
# never touches the engine data plane.
#
# MLX enforcement is optional at import time: fusion-trainer has no in-process
# MLX dependency (pure HTTP delegation), so `mlx.core` is imported lazily and a
# missing installation degrades to directive-following only (logged once).

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

LEASE_ACQUIRE_PATH = "/admin/api/memory/lease/acquire"
LEASE_HEARTBEAT_PATH = "/admin/api/memory/lease/{lease_id}/heartbeat"
LEASE_RELEASE_PATH = "/admin/api/memory/lease/{lease_id}"

DIRECTIVE_RUN = "RUN"
DIRECTIVE_THROTTLE = "THROTTLE"
DIRECTIVE_SOFT_PAUSE = "SOFT_PAUSE"
DIRECTIVE_PREEMPT = "PREEMPT"

GB = 1024**3
CACHE_LIMIT_FRACTION = 0.25
HEARTBEAT_MIN_INTERVAL_SEC = 1.0
PAUSE_POLL_SEC = 0.5
HTTP_TIMEOUT_SEC = 5.0
RELEASE_TIMEOUT_SEC = 3.0


# Base error for memory-lease protocol failures.
class LeaseError(RuntimeError):
    pass


# Engine could not grant the requested lease (503: queued / insufficient).
class LeaseDeniedError(LeaseError):
    pass


# Engine ordered PREEMPT — caller must checkpoint/cancel and release promptly.
class LeasePreemptedError(LeaseError):
    pass


# Backwards-friendly alias used in docs/plan prose.
LeaseDenied = LeaseDeniedError


@dataclass
class LeaseDirective:
    action: str
    throttle_ms: int = 0


@dataclass
class LeaseInfo:
    lease_id: str
    granted_gb: float


# Context manager wrapping a training loop with lease lifecycle + gating.
# Usage: with MemoryLeaseGuard(url, job_id, requested_gb, min_gb) as lease:
#            ... each micro-step: lease.step_gate(step, on_preempt=cb)
class MemoryLeaseGuard:
    def __init__(
        self,
        mlx_url: str,
        job_id: str,
        requested_gb: float,
        min_gb: float,
        ttl_sec: int = 15,
        source: str = "fusion-trainer",
    ):
        self.mlx_url = mlx_url.rstrip("/")
        self.job_id = job_id
        self.requested_gb = float(requested_gb)
        self.min_gb = float(min_gb)
        self.ttl_sec = int(ttl_sec)
        self.source = source
        self.lease_id: str | None = None
        self.granted_gb: float = 0.0
        self._last_hb = 0.0
        self._directive = LeaseDirective(DIRECTIVE_RUN)
        self._mx_warned = False

    # ------------------------------------------------------------------ HTTP
    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "X-Fusion-Route": "admin",
            "X-Fusion-Source": self.source,
        }

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.mlx_url}{path}",
            data=data,
            headers=self._headers(),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            with suppress(Exception):
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            if exc.code == 503:
                raise LeaseDeniedError(
                    f"memory lease denied (503) for job {self.job_id}: {detail}"
                ) from exc
            raise LeaseError(
                f"memory lease {method} {path} failed: HTTP {exc.code} {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise LeaseError(
                f"memory lease {method} {path} unreachable: {exc}"
            ) from exc
        if not body:
            return {}
        return json.loads(body)

    # ----------------------------------------------------------- MLX binding
    def _load_mx(self):
        try:
            import mlx.core as mx

            return mx
        except Exception as exc:
            if not self._mx_warned:
                self._mx_warned = True
                logger.warning(
                    "lease: mlx.core unavailable (%s) — metal memory limit not "
                    "enforced in this process, directives still honored",
                    exc,
                )
            return None

    def _enforce_metal_limit(self) -> None:
        mx = self._load_mx()
        if mx is None or self.granted_gb <= 0:
            return
        limit_bytes = int(self.granted_gb * GB)
        try:
            mx.metal.set_memory_limit(limit_bytes)
            mx.metal.set_cache_limit(int(limit_bytes * CACHE_LIMIT_FRACTION))
            logger.info(
                "lease: metal limit set to %.1fGB (cache %.2fGB) for job %s",
                self.granted_gb,
                self.granted_gb * CACHE_LIMIT_FRACTION,
                self.job_id,
            )
        except Exception as exc:
            logger.warning("lease: set_memory_limit failed (%s) — continuing", exc)

    def _memory_stats_gb(self) -> tuple[float, float]:
        mx = self._load_mx()
        if mx is None:
            return 0.0, 0.0
        try:
            active = mx.metal.get_active_memory() / GB
            peak = mx.metal.get_peak_memory() / GB
            return round(active, 2), round(peak, 2)
        except Exception as exc:
            logger.debug("lease: memory stats unavailable (%s)", exc)
            return 0.0, 0.0

    # ----------------------------------------------------------- lease cycle
    def __enter__(self) -> MemoryLeaseGuard:
        res = self._request(
            "POST",
            LEASE_ACQUIRE_PATH,
            {
                "job_id": self.job_id,
                "pid": os.getpid(),
                "requested_gb": self.requested_gb,
                "min_gb": self.min_gb,
                "ttl_sec": self.ttl_sec,
            },
        )
        self.lease_id = str(res["lease_id"])
        self.granted_gb = float(res.get("granted_gb", self.min_gb))
        logger.info(
            "lease: acquired lease_id=%s granted=%.1fGB (requested=%.1f min=%.1f) job=%s",
            self.lease_id,
            self.granted_gb,
            self.requested_gb,
            self.min_gb,
            self.job_id,
        )
        self._enforce_metal_limit()
        return self

    def step_gate(self, step: int, on_preempt: Callable[[], Any]) -> None:
        # Call after every micro-step mx.eval(): heartbeat at most once per
        # second, then react to the engine directive. SOFT_PAUSE loops without
        # burning compute; PREEMPT checkpoints and exits so the engine can
        # reclaim the lease immediately.
        now = time.monotonic()
        if now - self._last_hb >= HEARTBEAT_MIN_INTERVAL_SEC:
            self._sync_heartbeat(step)

        while self._directive.action == DIRECTIVE_SOFT_PAUSE:
            mx = self._load_mx()
            if mx is not None:
                with suppress(Exception):
                    mx.clear_cache()
            logger.debug(
                "lease: SOFT_PAUSE at step %s — waiting %.1fs", step, PAUSE_POLL_SEC
            )
            time.sleep(PAUSE_POLL_SEC)
            self._sync_heartbeat(step)

        if (
            self._directive.action == DIRECTIVE_THROTTLE
            and self._directive.throttle_ms > 0
        ):
            logger.debug(
                "lease: THROTTLE %sms at step %s", self._directive.throttle_ms, step
            )
            time.sleep(self._directive.throttle_ms / 1000.0)
        elif self._directive.action == DIRECTIVE_PREEMPT:
            logger.warning(
                "lease: PREEMPT at step %s — checkpointing and exiting", step
            )
            on_preempt()
            raise SystemExit(0)

    def poll_gate(self, step: int, on_preempt: Callable[[], Any]) -> None:
        # Poll-loop variant of step_gate for HTTP-delegated jobs: the trainer
        # owns no micro-step loop, so SOFT_PAUSE cannot pause the upstream job
        # from here (the engine enforces it on the inference queue); this gate
        # heartbeats once per poll, honors THROTTLE, and raises
        # LeasePreemptedError on PREEMPT after running the on_preempt callback
        # (caller cancels the engine job there).
        now = time.monotonic()
        if now - self._last_hb >= HEARTBEAT_MIN_INTERVAL_SEC:
            self._sync_heartbeat(step)
        if (
            self._directive.action == DIRECTIVE_THROTTLE
            and self._directive.throttle_ms > 0
        ):
            logger.debug(
                "lease: THROTTLE %sms at poll %s", self._directive.throttle_ms, step
            )
            time.sleep(self._directive.throttle_ms / 1000.0)
        elif self._directive.action == DIRECTIVE_PREEMPT:
            logger.warning(
                "lease: PREEMPT at poll %s — invoking preempt callback", step
            )
            on_preempt()
            raise LeasePreemptedError(
                f"job preempted by memory lease (lease_id={self.lease_id})"
            )

    def _sync_heartbeat(self, step: int) -> None:
        if not self.lease_id:
            raise LeaseError("heartbeat outside lease context — __enter__ first")
        self._last_hb = time.monotonic()
        active_gb, peak_gb = self._memory_stats_gb()
        payload = {"step": step, "active_gb": active_gb, "peak_gb": peak_gb}
        try:
            res = self._request(
                "POST", LEASE_HEARTBEAT_PATH.format(lease_id=self.lease_id), payload
            )
        except LeaseError as exc:
            # Transient engine hiccups must not kill a training run; keep the
            # last directive. The engine reclaims the lease via ttl/pid probe
            # if this process truly dies.
            logger.warning("lease: heartbeat failed (%s) — keeping last directive", exc)
            return
        action = str(res.get("directive", DIRECTIVE_RUN))
        throttle_ms = int(res.get("throttle_ms", 0) or 0)
        if (
            action != self._directive.action
            or throttle_ms != self._directive.throttle_ms
        ):
            logger.info(
                "lease: directive %s -> %s (throttle=%sms) step=%s",
                self._directive.action,
                action,
                throttle_ms,
                step,
            )
        self._directive = LeaseDirective(action, throttle_ms)

    def release(self) -> None:
        if not self.lease_id:
            return
        path = LEASE_RELEASE_PATH.format(lease_id=self.lease_id)
        self.lease_id = None
        mx = self._load_mx()
        if mx is not None:
            with suppress(Exception):
                mx.clear_cache()
        try:
            self._request("DELETE", path)
            logger.info("lease: released job=%s", self.job_id)
        except LeaseError as exc:
            logger.warning("lease: release failed (%s) — engine will ttl-recover", exc)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


# Requested lease size defaults (GB) when no explicit estimate is available;
# env FUSION_TRAINER_LEASE_GB / FUSION_TRAINER_LEASE_MIN_GB override.
DEFAULT_REQUESTED_GB = 16.0
DEFAULT_MIN_GB = 8.0


def lease_enabled() -> bool:
    return os.environ.get("FUSION_TRAINER_MEMORY_LEASE", "").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
    )


def apply_config_lease(max_lease_gb: float) -> None:
    # fusion-cli #168 contract: the CLI config's max_lease_gb seeds the lease
    # size when the operator env override is unset (env stays the explicit
    # operator knob and wins). 0 = no config knob. Called once at trainer/CLI
    # startup, before any job acquires a lease.
    gb = float(max_lease_gb or 0.0)
    if gb <= 0:
        return
    if os.environ.get("FUSION_TRAINER_LEASE_GB", "").strip():
        logger.info(
            "lease: FUSION_TRAINER_LEASE_GB env set — config max_lease_gb=%.1f ignored",
            gb,
        )
        return
    os.environ["FUSION_TRAINER_LEASE_GB"] = str(gb)
    logger.info("lease: config max_lease_gb=%.1f applied (env unset)", gb)


def acquire_job_lease(job_id: str, mlx_url: str, requested_gb: float = 0.0) -> Any:
    # Env-gated factory for HTTP-delegated jobs. Returns an entered
    # MemoryLeaseGuard, or None when disabled or when the engine denies /
    # cannot be reached — lease co-tenancy is best-effort from the trainer
    # side; the engine remains the memory authority and admission gate.
    # Caller MUST call release() in a finally when a guard is returned.
    if not lease_enabled():
        return None
    if requested_gb <= 0:
        requested_gb = float(
            os.environ.get("FUSION_TRAINER_LEASE_GB", "") or DEFAULT_REQUESTED_GB
        )
    min_gb = float(os.environ.get("FUSION_TRAINER_LEASE_MIN_GB", "") or DEFAULT_MIN_GB)
    guard = MemoryLeaseGuard(
        mlx_url=mlx_url,
        job_id=job_id,
        requested_gb=requested_gb,
        min_gb=min_gb,
    )
    try:
        return guard.__enter__()
    except LeaseError as exc:
        logger.warning(
            "lease: acquire failed for job %s (%s) — continuing without lease",
            job_id,
            exc,
        )
        return None
