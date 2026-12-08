# RFC-012 stage 3b (issue #170): qualified episode manifests -> SFT/DPO.
#
# Consumes fusion-eval episode manifests (JSONL, one record per episode)
# and re-verifies rather than trusting: deterministic PASS requires a real
# diff plus associated test exit 0, protocol-clean, waste <= 15%, not
# DEGRADE, not tainted/permission-denied, redaction confirmed. Trimmed
# ("trajectory surgery") episodes must replay from the pre-cut snapshot
# (replay_verified), otherwise the ORIGINAL evidence is kept and the
# episode never enters an export — no synthesized "did it right the
# first time".
#
# DPO pairing: byte-identical normalized prefixes (tool schemas, file
# versions, permission context included); the same pair_group_id does NOT
# imply the same prefix — every pair is re-checked. Excluded: pairs
# depending on newly read files, length ratio > 3, duplicates, or over
# the target tokenizer length. Dedupe per task family and split
# train/holdout BEFORE mixing so the same task family never crosses sets.
#
# Batch export: per-domain thresholds (200 SFT / 100 DPO), 75:25 anchor
# mixing, manifest with hashes, sources, splits and rule versions.
# Export is blocked until all gates pass, and the manifest carries no
# timestamps or absolute paths so replaying a batch into a clean
# directory reproduces identical manifest hashes.

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

EPISODE_SCHEMA_VERSION = 1
MAX_WASTE = 0.15
MAX_PAIR_LENGTH_RATIO = 3.0
DEFAULT_MAX_PAIR_TOKENS = 4096
APPROX_CHARS_PER_TOKEN = 4
DEFAULT_DOMAIN_THRESHOLDS = {"sft": 200, "dpo": 100}
DEFAULT_ANCHOR_RATIO = 0.25
HOLDOUT_RATIO = 0.25
_EXPORT_EXCLUSION_REASONS = (
    "missing_diff",
    "test_not_passing",
    "protocol_dirty",
    "degraded",
    "waste_over_budget",
    "tainted",
    "permission_denied",
    "redaction_not_confirmed",
    "consent_withdrawn",
    "trim_not_replayed",
)


class EpisodeIngestError(Exception):
    pass


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def prefix_key(rec: dict[str, Any]) -> str:
    # Byte-identical normalized prefix: tool schemas, file versions and
    # permission context included. Canonical JSON, sort_keys, no floats.
    payload = {
        "tools": rec.get("tools") or [],
        "file_versions": rec.get("file_versions") or {},
        "permission_context": rec.get("permission_context") or "",
        "prompt": rec.get("prompt") or "",
    }
    return _sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def verify_episode(rec: dict[str, Any]) -> tuple[bool, str]:
    # Re-verify rather than trust (RFC-012 3b). Returns (exportable, reason).
    if rec.get("tainted"):
        return False, "tainted"
    if rec.get("permission_denied"):
        return False, "permission_denied"
    if rec.get("consent_withdrawn"):
        return False, "consent_withdrawn"
    if not rec.get("redaction_confirmed"):
        return False, "redaction_not_confirmed"
    if rec.get("degraded"):
        return False, "degraded"
    waste = rec.get("waste")
    if not isinstance(waste, (int, float)) or waste < 0 or waste > MAX_WASTE:
        return False, "waste_over_budget"
    if rec.get("trimmed") and not rec.get("replay_verified"):
        # Trajectory surgery without a verified pre-cut snapshot replay:
        # keep the original evidence, never synthesize a clean pass.
        return False, "trim_not_replayed"
    if rec.get("outcome") == "pass":
        if not str(rec.get("final_diff") or "").strip():
            return False, "missing_diff"
        if rec.get("test_exit") != 0:
            return False, "test_not_passing"
        if not rec.get("protocol_clean"):
            return False, "protocol_dirty"
    return True, ""


def load_episode_manifest(path: Path) -> tuple[list[dict[str, Any]], str]:
    if not path.is_file():
        raise EpisodeIngestError(f"episode manifest not found: {path}")
    digest = sha256_file(path)
    records: list[dict[str, Any]] = []
    bad = 0
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError as exc:
            bad += 1
            logger.warning("skip corrupt episode line %d in %s: %s", lineno, path, exc)
            continue
        if not isinstance(rec, dict):
            bad += 1
            continue
        if rec.get("schema_version") != EPISODE_SCHEMA_VERSION:
            bad += 1
            logger.warning(
                "skip episode line %d: schema_version=%r != %d",
                lineno,
                rec.get("schema_version"),
                EPISODE_SCHEMA_VERSION,
            )
            continue
        if not rec.get("episode_id") or not rec.get("task_id"):
            bad += 1
            continue
        records.append(rec)
    if not records:
        raise EpisodeIngestError(
            f"no valid episode records in {path} (skipped {bad} bad lines)"
        )
    if bad:
        logger.warning(
            "loaded %d episodes from %s, skipped %d bad lines", len(records), path, bad
        )
    logger.info(
        "loaded %d episode records from %s (sha256=%s)", len(records), path, digest[:12]
    )
    return records, digest


def qualified_sft(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Passed + fully verified episodes -> SFT samples (messages preserved).
    samples = []
    excluded: dict[str, int] = {}
    for rec in records:
        ok, reason = verify_episode(rec)
        if not ok or rec.get("outcome") != "pass":
            if rec.get("outcome") == "pass":
                excluded[reason] = excluded.get(reason, 0) + 1
            continue
        messages = rec.get("messages")
        if not isinstance(messages, list) or not messages:
            excluded["no_messages"] = excluded.get("no_messages", 0) + 1
            continue
        samples.append(
            {
                "messages": messages,
                "task_id": rec.get("task_id", ""),
                "task_family": rec.get("task_family") or rec.get("task_id", ""),
                "domain": rec.get("domain")
                or rec.get("task_family")
                or rec.get("task_id", ""),
            }
        )
    for reason, count in sorted(excluded.items()):
        logger.warning("sft: excluded %d passed episodes (%s)", count, reason)
    logger.info("qualified %d SFT samples from %d episodes", len(samples), len(records))
    return samples


def qualified_failures(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Clean, alignable failures eligible as DPO rejected side.
    fails = []
    for rec in records:
        if rec.get("outcome") == "pass":
            continue
        ok, reason = verify_episode(rec)
        if ok:
            fails.append(rec)
    logger.info("qualified %d clean failure episodes", len(fails))
    return fails


def _assistant_len(messages: Any) -> int:
    total = 0
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "assistant":
            content = m.get("content")
            if isinstance(content, str):
                total += len(content)
            for tc in m.get("tool_calls") or []:
                total += len(json.dumps(tc.get("function") or {}, sort_keys=True))
    return total


def _rejected_new_files(chosen: dict[str, Any], rejected: dict[str, Any]) -> list[str]:
    # Post-error new-file dependency: the failed trajectory reads files the
    # passing one never opened — the pair encodes an unreproducible branch.
    chosen_files = set(chosen.get("files_read") or [])
    return [f for f in (rejected.get("files_read") or []) if f not in chosen_files]


def build_dpo_pairs(
    records: list[dict[str, Any]],
    max_pair_tokens: int = DEFAULT_MAX_PAIR_TOKENS,
) -> list[dict[str, Any]]:
    # Same pair_group_id does NOT imply the same prefix: the prefix key is
    # recomputed per record and compared byte-for-byte before pairing.
    max_chars = max_pair_tokens * APPROX_CHARS_PER_TOKEN
    passes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    fails: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for rec in records:
        ok, reason = verify_episode(rec)
        if not ok:
            continue
        gid = str(rec.get("pair_group_id") or "")
        slot = passes if rec.get("outcome") == "pass" else fails
        slot.setdefault(gid, {}).setdefault(prefix_key(rec), []).append(rec)

    pairs = []
    excluded: dict[str, int] = {}
    seen_pair_hash: set[str] = set()
    seen_family: set[str] = set()
    for gid, by_prefix in sorted(fails.items()):
        for pkey, fails_list in sorted(by_prefix.items()):
            pass_list = passes.get(gid, {}).get(pkey) or []
            if not pass_list:
                continue
            chosen = pass_list[0]
            for rejected in fails_list:
                family = str(chosen.get("task_family") or chosen.get("task_id", ""))
                if family in seen_family:
                    excluded["family_duplicate"] = (
                        excluded.get("family_duplicate", 0) + 1
                    )
                    continue
                new_files = _rejected_new_files(chosen, rejected)
                if new_files:
                    excluded["new_file_dependency"] = (
                        excluded.get("new_file_dependency", 0) + 1
                    )
                    continue
                chosen_len = _assistant_len(chosen.get("messages"))
                rejected_len = _assistant_len(rejected.get("messages"))
                lo, hi = sorted((chosen_len, rejected_len))
                if lo > 0 and hi / lo > MAX_PAIR_LENGTH_RATIO:
                    excluded["length_ratio"] = excluded.get("length_ratio", 0) + 1
                    continue
                pair_text = json.dumps(
                    {
                        "prompt": chosen.get("prompt", ""),
                        "chosen": chosen.get("messages"),
                        "rejected": rejected.get("messages"),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                if _sha256_text(pair_text) in seen_pair_hash:
                    excluded["duplicate"] = excluded.get("duplicate", 0) + 1
                    continue
                total_chars = (
                    len(str(chosen.get("prompt") or "")) + chosen_len + rejected_len
                )
                if total_chars > max_chars:
                    excluded["over_target_length"] = (
                        excluded.get("over_target_length", 0) + 1
                    )
                    continue
                seen_pair_hash.add(_sha256_text(pair_text))
                seen_family.add(family)
                pairs.append(
                    {
                        "prompt": chosen.get("prompt", ""),
                        "chosen": chosen.get("messages"),
                        "rejected": rejected.get("messages"),
                        "task_id": chosen.get("task_id", ""),
                        "task_family": family,
                        "domain": chosen.get("domain") or family,
                        "pair_group_id": gid,
                        "prefix_key": pkey,
                    }
                )
    for reason, count in sorted(excluded.items()):
        logger.warning("dpo: excluded %d candidate pairs (%s)", count, reason)
    logger.info("built %d verified DPO pairs", len(pairs))
    return pairs


def split_train_holdout(
    items: list[dict[str, Any]], holdout_ratio: float = HOLDOUT_RATIO
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    # Split by task family BEFORE mixing so the same task family never
    # crosses sets. Deterministic: sha256(family) bucketing, no RNG.
    train, holdout = [], []
    for item in sorted(
        items,
        key=lambda x: (
            str(x.get("task_family") or x.get("task_id", "")),
            str(x.get("task_id", "")),
        ),
    ):
        family = str(item.get("task_family") or item.get("task_id", ""))
        bucket = int(_sha256_text(family)[:8], 16) % 100
        (holdout if bucket < int(holdout_ratio * 100) else train).append(item)
    logger.info(
        "split %d train / %d holdout (by task family)", len(train), len(holdout)
    )
    return train, holdout


def export_batch(
    sft_samples: list[dict[str, Any]],
    dpo_pairs: list[dict[str, Any]],
    out_dir: Path,
    anchor_sft: list[dict[str, Any]] | None = None,
    anchor_dpo: list[dict[str, Any]] | None = None,
    thresholds: dict[str, int] | None = None,
    anchor_ratio: float = DEFAULT_ANCHOR_RATIO,
    rule_versions: dict[str, str] | None = None,
) -> dict[str, Any]:
    # Per-domain thresholds (200 SFT / 100 DPO defaults), 75:25 anchor
    # mixing, manifest with hashes/sources/splits/rule versions. The
    # manifest carries no timestamps and no absolute paths so replaying
    # the batch into a clean directory reproduces identical hashes.
    thresholds = thresholds or DEFAULT_DOMAIN_THRESHOLDS
    rule_versions = rule_versions or {"episode_ingest": "rfc012-3b@1"}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_train, sft_holdout = split_train_holdout(sft_samples)
    dpo_train, dpo_holdout = split_train_holdout(dpo_pairs)

    # Domain bucketing is coarser than task family: thresholds are per
    # domain (e.g. "office"), dedupe/split are per task family.
    by_domain_sft: dict[str, int] = {}
    for s in sft_samples:
        d = str(s.get("domain") or s.get("task_family") or s.get("task_id", ""))
        by_domain_sft[d] = by_domain_sft.get(d, 0) + 1
    by_domain_dpo: dict[str, int] = {}
    for p in dpo_pairs:
        d = str(p.get("domain") or p.get("task_family") or p.get("task_id", ""))
        by_domain_dpo[d] = by_domain_dpo.get(d, 0) + 1
    blocked = []
    if not by_domain_sft or max(by_domain_sft.values()) < thresholds["sft"]:
        blocked.append(
            f"sft below threshold {thresholds['sft']} (max per domain: {max(by_domain_sft.values()) if by_domain_sft else 0})"
        )
    if not by_domain_dpo or max(by_domain_dpo.values()) < thresholds["dpo"]:
        blocked.append(
            f"dpo below threshold {thresholds['dpo']} (max per domain: {max(by_domain_dpo.values()) if by_domain_dpo else 0})"
        )
    if blocked:
        raise EpisodeIngestError(
            "export blocked — batch gates not met: " + "; ".join(blocked)
        )

    def _mix(
        new_items: list[dict[str, Any]], anchor_items: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        # 75:25 new:anchor by count of the new side.
        if not anchor_items:
            return list(new_items)
        n_anchor = int(len(new_items) * anchor_ratio / (1.0 - anchor_ratio))
        return list(new_items) + list(anchor_items[:n_anchor])

    sft_final = _mix(sft_train, anchor_sft)
    dpo_final = _mix(dpo_train, anchor_dpo)

    sft_path = out_dir / "sft_batch.jsonl"
    with open(sft_path, "w", encoding="utf-8") as fh:
        for s in sft_final:
            fh.write(json.dumps(s, ensure_ascii=False, sort_keys=True) + "\n")
    dpo_path = out_dir / "dpo_batch.jsonl"
    with open(dpo_path, "w", encoding="utf-8") as fh:
        for p in dpo_final:
            fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")

    manifest = {
        "schema_version": EPISODE_SCHEMA_VERSION,
        "rule_versions": rule_versions,
        "thresholds": thresholds,
        "anchor_ratio": anchor_ratio,
        "holdout_ratio": HOLDOUT_RATIO,
        "sources": {
            "sft_qualified": len(sft_samples),
            "dpo_qualified": len(dpo_pairs),
            "anchor_sft": len(anchor_sft or []),
            "anchor_dpo": len(anchor_dpo or []),
        },
        "splits": {
            "sft_train": len(sft_train),
            "sft_holdout": len(sft_holdout),
            "dpo_train": len(dpo_train),
            "dpo_holdout": len(dpo_holdout),
            "sft_final": len(sft_final),
            "dpo_final": len(dpo_final),
        },
        "by_domain": {"sft": by_domain_sft, "dpo": by_domain_dpo},
        "files": {
            "sft_batch.jsonl": {
                "sha256": sha256_file(sft_path),
                "samples": len(sft_final),
            },
            "dpo_batch.jsonl": {
                "sha256": sha256_file(dpo_path),
                "pairs": len(dpo_final),
            },
        },
        "gates": {
            "sft_threshold": thresholds["sft"],
            "dpo_threshold": thresholds["dpo"],
            "passed": True,
        },
    }
    manifest_path = out_dir / "batch_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2, sort_keys=True)
    logger.info(
        "exported batch: %d SFT + %d DPO -> %s", len(sft_final), len(dpo_final), out_dir
    )
    return manifest
