"""Training-manifest provenance for adapters (P49 trainer side).

Emits an immutable, content-addressed training_manifest.json beside the
adapter: what bytes were produced, what base model they modify, what code
and configuration trained them, and what data sources shaped them. The
serving side (fusion-mlx) consumes this manifest to extend the execution-
identity pin (adapter_path + adapter_sha256) with provenance.

Design note: rsi-research/docs/adapter-provenance-design-note-2026-12-28.md
"""

import dataclasses
import hashlib
import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_NAME = "training_manifest.json"
ADAPTER_WEIGHTS = "adapters.safetensors"
MANIFEST_SCHEMA_VERSION = 1


def file_sha256(path: Path | str) -> str:
    """Streaming sha256 of a file (datasets can be larger than memory)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def trainer_git_commit(repo_hint: Path | str | None = None) -> str | None:
    """Best-effort trainer commit sha; None outside a git repo."""
    cmd = ["git", "rev-parse", "HEAD"]
    try:
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
            cwd=str(repo_hint) if repo_hint else None,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("trainer commit lookup failed: %s", exc)
        return None
    if out.returncode != 0:
        logger.warning("trainer commit lookup failed: %s", out.stderr.strip())
        return None
    return out.stdout.strip() or None


def _config_sha256(config: Any) -> str:
    payload = json.dumps(dataclasses.asdict(config), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _hash_sources(data_sources: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    hashed: list[dict[str, Any]] = []
    for src in data_sources or []:
        path = src.get("path", "")
        entry = {
            "source_id": src.get("source_id", ""),
            "path": path,
            "content_sha256": None,
            "n_bytes": None,
        }
        if path and os.path.isfile(path):
            p = Path(path)
            entry["content_sha256"] = file_sha256(p)
            entry["n_bytes"] = p.stat().st_size
        else:
            logger.warning("manifest data source not resolvable: %s", path)
        hashed.append(entry)
    return hashed


def build_training_manifest(
    adapter_dir: Path | str,
    *,
    base_model_id: str,
    config: Any,
    trainer_commit: str | None = None,
    data_sources: list[dict[str, Any]] | None = None,
    gate_ref: dict[str, Any] | None = None,
    effect_summary: dict[str, Any] | None = None,
    base_model_sha256: str | None = None,
) -> dict[str, Any]:
    """Build the training manifest for an adapter directory.

    Fail-closed: raises FileNotFoundError when adapter weights are absent.
    gate_ref / effect_summary stay None until the P7 gate machinery and the
    accept-run effect check are wired to publish into them.
    """
    d = Path(adapter_dir)
    weights = d / ADAPTER_WEIGHTS
    if not weights.exists():
        raise FileNotFoundError(f"adapter weights missing: {weights}")
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "adapter_path": str(weights),
        "adapter_sha256": file_sha256(weights),
        "base_model_id": base_model_id,
        "base_model_sha256": base_model_sha256,
        "trainer_commit": trainer_commit,
        "trainer_config_sha256": _config_sha256(config),
        "training_data_sources": _hash_sources(data_sources),
        "gate_ref": gate_ref,
        "effect_summary": effect_summary,
    }
    logger.info(
        "training manifest built: adapter=%s sources=%d commit=%s",
        d,
        len(manifest["training_data_sources"]),
        (trainer_commit or "")[:12],
    )
    return manifest


def manifest_sha256(manifest: dict[str, Any]) -> str:
    """Content address over the manifest body (excludes its own sha field)."""
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    payload = json.dumps(body, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def write_training_manifest(adapter_dir: Path | str, manifest: dict[str, Any]) -> Path:
    """Write training_manifest.json atomically next to the adapter weights."""
    d = Path(adapter_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / MANIFEST_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    os.replace(tmp, path)
    logger.info(
        "training manifest written: %s (sha=%s)",
        path,
        manifest.get("manifest_sha256", "")[:12],
    )
    return path
