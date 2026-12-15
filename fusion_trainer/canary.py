# fusion-eval#95: deterministic canary decision consumer. Registration is a
# separate mutation from verdict-driven promotion/rollback. A transport failure
# never counts as a completed routing change.

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

CANARY_TIMEOUT_S = 5.0


def _gateway_key() -> str:
    key = os.environ.get("FUSION_CLIENT_KEY", "").strip()
    if key:
        return key
    try:
        from fusion_core.config import client_key

        return client_key() or ""
    except Exception as exc:
        logger.warning("canary gateway key resolution failed: %s", exc)
        return ""


def _request(
    gateway_url: str, method: str, path: str, payload: dict[str, Any] | None = None
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    key = _gateway_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        gateway_url.rstrip("/") + path,
        data=data,
        headers=headers,
        method=method,
    )
    with urllib.request.urlopen(request, timeout=CANARY_TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8") or "{}")


def apply_canary_verdict(
    gateway_url: str,
    model: str,
    adapter: str,
    verdict: str,
    traffic_share: float = 0.1,
) -> dict[str, Any]:
    if verdict not in {"promote", "rollback", "hold"}:
        logger.warning(
            "canary verdict rejected model=%s adapter=%s verdict=%s",
            model,
            adapter,
            verdict,
        )
        return {"registered": False, "action": "hold", "reason": "unsupported verdict"}
    try:
        _request(
            gateway_url,
            "POST",
            "/admin/api/canary/register",
            {
                "model": model,
                "adapter": adapter,
                "traffic_share": traffic_share,
                "sticky": True,
            },
        )
    except Exception as exc:
        logger.error(
            "canary registration failed model=%s adapter=%s: %s", model, adapter, exc
        )
        return {"registered": False, "action": "unregistered", "reason": str(exc)}
    if verdict == "hold":
        logger.info("canary verdict hold model=%s adapter=%s", model, adapter)
        return {"registered": True, "action": "hold"}
    try:
        if verdict == "promote":
            response = _request(
                gateway_url,
                "POST",
                "/admin/api/canary/promote",
                {"model": model, "adapter": adapter},
            )
        else:
            response = _request(
                gateway_url,
                "DELETE",
                "/admin/api/canary/" + urllib.parse.quote(adapter, safe=""),
            )
    except Exception as exc:
        logger.error(
            "canary verdict mutation failed model=%s adapter=%s verdict=%s: %s",
            model,
            adapter,
            verdict,
            exc,
        )
        return {"registered": True, "action": "mutation_failed", "reason": str(exc)}
    action = "promoted" if verdict == "promote" else "rolled_back"
    logger.info(
        "canary verdict applied model=%s adapter=%s action=%s", model, adapter, action
    )
    return {"registered": True, "action": action, "response": response}
