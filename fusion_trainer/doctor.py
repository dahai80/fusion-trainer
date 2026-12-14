# Environment diagnostics for the ft CLI (M1 deliverable: "ft doctor").
# Deterministic, read-only probes only — never mutates config or state.
# Severity model: "fatal" checks block the command (engine unreachable, disk
# critically low); "warn" checks degrade but still allow training (gateway,
# hub key, sandbox, memory pressure, wired limit info).

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MLX_PORT = 11434
GATEWAY_PORT_DEFAULT = 11432
DISK_MIN_FREE_GB = 20.0
PROBE_TIMEOUT_S = 5.0
MEMORY_MIN_AVAILABLE_GB = 8.0
SWAP_MAX_PERCENT = 50.0


def _check_engine(port: int) -> dict[str, Any]:
    from .mlx_client import MLXFineTuneClient

    client = MLXFineTuneClient(port=port)
    try:
        models = client.health()
    except Exception as exc:
        return {
            "name": "fusion-mlx engine",
            "ok": False,
            "severity": "fatal",
            "detail": f"unreachable on :{port} ({type(exc).__name__}: {exc})",
            "fix": "start fusion-mlx (~/fusion/fusion-mlx/start.sh start) or set FUSION_MLX_PORT to the engine port",
        }
    data = models.get("data") if isinstance(models, dict) else None
    count = len(data) if isinstance(data, list) else 0
    detail = f"reachable on :{port}, {count} model(s) listed"
    loaded = [
        str(r.get("id")) for r in (data or []) if isinstance(r, dict) and r.get("id")
    ]
    if loaded:
        shown = ", ".join(loaded[:3]) + (" ..." if len(loaded) > 3 else "")
        detail += f": {shown}"
    return {
        "name": "fusion-mlx engine",
        "ok": True,
        "severity": "fatal",
        "detail": detail,
        "fix": "",
    }


def _check_finetunable_models(port: int) -> dict[str, Any]:
    from .mlx_client import MLXFineTuneClient

    try:
        rows = MLXFineTuneClient(port=port).list_finetunable_models()
    except Exception as exc:
        return {
            "name": "fine-tune models",
            "ok": False,
            "severity": "warn",
            "detail": (
                f"model list probe failed on :{port} ({type(exc).__name__}: {exc}) — "
                "X-Fusion-Source gating or admin key likely missing"
            ),
            "fix": "set FUSION_MLX_SOURCE / FUSION_ADMIN_KEY per README auth matrix",
        }
    return {
        "name": "fine-tune models",
        "ok": True,
        "severity": "warn",
        "detail": f"{len(rows)} fine-tunable model(s) registered",
        "fix": "",
    }


def _check_gateway() -> dict[str, Any]:
    # Soft check: fine-tune endpoints are NOT proxied by the gateway — the
    # trainer talks to the engine directly — so a gateway miss is a warning.
    import httpx

    gateway_url = os.environ.get("FUSION_GATEWAY_URL", "").strip() or (
        f"http://localhost:{GATEWAY_PORT_DEFAULT}"
    )
    try:
        resp = httpx.get(
            f"{gateway_url.rstrip('/')}/v1/models", timeout=PROBE_TIMEOUT_S
        )
    except Exception as exc:
        return {
            "name": "fusion-gateway",
            "ok": False,
            "severity": "warn",
            "detail": f"{gateway_url} unreachable ({type(exc).__name__}) — direct-engine mode only",
            "fix": "start fusion-gateway (:11432) if serving traffic routes through it",
        }
    if resp.status_code != 200:
        return {
            "name": "fusion-gateway",
            "ok": False,
            "severity": "warn",
            "detail": f"{gateway_url} returned HTTP {resp.status_code} on /v1/models",
            "fix": "check gateway auth config (config.yaml auth.api_keys)",
        }
    return {
        "name": "fusion-gateway",
        "ok": True,
        "severity": "warn",
        "detail": f"{gateway_url} healthy",
        "fix": "",
    }


def _check_hub_key() -> dict[str, Any]:
    key = os.environ.get("FUSION_MODEL_HUB_API_KEY", "").strip()
    if not key:
        return {
            "name": "hub API key",
            "ok": False,
            "severity": "warn",
            "detail": "FUSION_MODEL_HUB_API_KEY not set — hub publish will 401 (by design: gateway admin key is not a hub key)",
            "fix": "mint with: fmh keys create",
        }
    return {
        "name": "hub API key",
        "ok": True,
        "severity": "warn",
        "detail": "FUSION_MODEL_HUB_API_KEY set (fmh-* hub key)",
        "fix": "",
    }


def _check_memory() -> dict[str, Any]:
    detail_parts: list[str] = []
    try:
        import psutil

        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        total_gb = vm.total / 1024**3
        avail_gb = vm.available / 1024**3
        # swap pressure computed against total unified memory (swap_memory
        # .percent is OS-specific; used/total is deterministic across fakes)
        swap_pct = (swap.used / vm.total * 100.0) if vm.total else 0.0
    except Exception as exc:
        return {
            "name": "unified memory",
            "ok": True,
            "severity": "warn",
            "detail": f"psutil unavailable ({exc}) — skipped",
            "fix": "",
        }
    ok = avail_gb >= MEMORY_MIN_AVAILABLE_GB and swap_pct < SWAP_MAX_PERCENT
    detail = (
        f"unified memory {total_gb:.0f}GB total / {avail_gb:.1f}GB available, "
        f"swap {swap_pct:.0f}% used"
    )
    if not ok:
        detail += " — high pressure: close resident models before training"
    detail_parts.append(detail)
    # macOS wired limit: 0 / failure = Metal auto-sizes (default); a set value
    # is the effective Metal ceiling — report it so operators can align it
    # with the fusion-mlx memory budget.
    try:
        out = subprocess.run(
            ["sysctl", "-n", "iogpu.wired_limit_mb"],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=True,
        ).stdout.strip()
        mb = int(out)
        if mb > 0:
            detail_parts.append(
                f"iogpu.wired_limit_mb={mb} ({mb / 1024:.0f}GB Metal ceiling)"
            )
        else:
            detail_parts.append("iogpu.wired_limit_mb at macOS default (0)")
    except Exception:
        detail_parts.append("iogpu.wired_limit_mb at macOS default (0)")
    return {
        "name": "unified memory",
        "ok": ok,
        "severity": "warn",
        "detail": "; ".join(detail_parts),
        "fix": "free resident inference models or lower batch/max_seq_length"
        if not ok
        else "",
    }


def _check_disk() -> dict[str, Any]:
    free_gb = shutil.disk_usage(os.getcwd()).free / 1024**3
    if free_gb < DISK_MIN_FREE_GB:
        return {
            "name": "disk headroom",
            "ok": False,
            "severity": "fatal",
            "detail": f"disk free {free_gb:.1f}GB < {DISK_MIN_FREE_GB:.0f}GB minimum "
            "(checkpoints + merged models need headroom)",
            "fix": "free disk space (runtime_cache/, old adapters) before training",
        }
    return {
        "name": "disk headroom",
        "ok": True,
        "severity": "fatal",
        "detail": f"disk free {free_gb:.1f}GB",
        "fix": "",
    }


def _check_sandbox() -> dict[str, Any]:
    if shutil.which("sandbox-exec") is None:
        return {
            "name": "sandbox-exec",
            "ok": False,
            "severity": "warn",
            "detail": "not found — RLSL code/math sandbox modes unavailable",
            "fix": "sandbox-exec ships with macOS; check PATH / macOS version",
        }
    return {
        "name": "sandbox-exec",
        "ok": True,
        "severity": "warn",
        "detail": "available",
        "fix": "",
    }


def run_doctor(port: int = 0) -> dict[str, Any]:
    port = port or int(os.environ.get("FUSION_MLX_PORT", "") or DEFAULT_MLX_PORT)
    checks: list[dict[str, Any]] = []
    engine = _check_engine(port)
    checks.append(engine)
    if engine["ok"]:
        checks.append(_check_finetunable_models(port))
    checks.append(_check_gateway())
    checks.append(_check_hub_key())
    checks.append(_check_memory())
    checks.append(_check_disk())
    checks.append(_check_sandbox())
    fatal_count = sum(1 for c in checks if not c["ok"] and c["severity"] == "fatal")
    warn_count = sum(1 for c in checks if not c["ok"] and c["severity"] == "warn")
    logger.info(
        "doctor: %d checks, fatal=%d, warn=%d, port=%d",
        len(checks),
        fatal_count,
        warn_count,
        port,
    )
    return {
        "checks": checks,
        "ok": fatal_count == 0,
        "fatal_count": fatal_count,
        "warn_count": warn_count,
    }
