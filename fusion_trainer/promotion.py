"""Eval-gated promotion with Wilson CI non-overlap (issue #134, phase-2).

The #82 gate compared point pass rates — a 1-task swing (3.3pp at n=30)
could promote or discard a round inside the noise band. Phase-2 makes
promotion statistical: a candidate adapter promotes only when its Wilson
95% CI sits strictly above the incumbent's (non-overlap) and above the
E-2 noise-floor band when one is registered. Deterministic and LLM-free
(rule 5): the decision is computable from counts alone, and every
promotion/rejection appends a claims-registry row (C-1 discipline) so the
claim "this adapter is better" is registered before use.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

WILSON_Z = 1.959963984540054
CLAIMS_ROW_RE = re.compile(r"^\|\s*CL-(\d+)\s*\|")

# Pre-registered minimum sample size for a promotion decision (E-3 table).
#
# Rationale (fusion-eval docs/baselines/h2h-1102-150.md, E-3 protocol rule):
# resolving a 13pp point gap at 95% confidence needs a Wilson half-width
# well under 13pp -> n >= 150 per arm (+-8pp worst case). The per-domain
# noise-floor protocol (CL-006..CL-009) pre-registered n=30 (repeat-3
# majority vote). MIN_N defaults to 30 — the smallest pre-registered
# protocol n on record: at p~0.5 that is a ~+-16pp half-width, enough to
# separate only large (~>=26pp) gaps (it catches CL-003-class round
# regressions, not 13pp-class claims — use min_n=150 for those). A round
# evaluated below the pre-registered n is underpowered: it can never
# promote (fail-closed), regardless of the point estimate.
MIN_N = 30

# RFC-012 stage 3a (issue #170): the eval ROI verdict is an additional
# veto on top of the statistical gates owned by this module. Promotion
# requires eval's PROMOTE (pass-rate +2pp, compute TPRT regression <= 5%,
# anchor PPL <= 0.10, waste <= 20%); an INCONCLUSIVE ROI blocks promotion
# even when the statistical gate alone would pass — missing evidence
# never counts as evidence of improvement.
ROI_VERDICT_PASS = "PROMOTE"


def roi_veto(roi: dict[str, Any] | None) -> dict[str, Any] | None:
    """Evaluate the RFC-012 ROI verdict as a promotion veto (issue #170).

    roi: the eval report's ROI decision record — at minimum
    {verdict: PROMOTE|REJECT|INCONCLUSIVE}; PROMOTE records should carry
    pass_rate_delta_pp / tprt_compute_regression / anchor_ppl_delta /
    waste so the thresholds are re-checked here rather than trusted.
    Returns None when the ROI does not block, else a dict explaining the
    veto (consumed by gate_promotion).
    """
    if not roi:
        return None
    verdict = str(roi.get("verdict") or "").upper()
    if verdict == ROI_VERDICT_PASS:
        # Re-check the PROMOTE thresholds; a PROMOTE with out-of-band
        # metrics is treated as INCONCLUSIVE (fail-closed).
        drift = []
        delta_pp = roi.get("pass_rate_delta_pp")
        if isinstance(delta_pp, (int, float)) and delta_pp < 2.0:
            drift.append(f"pass_rate_delta_pp={delta_pp} < 2.0")
        tprt = roi.get("tprt_compute_regression")
        if isinstance(tprt, (int, float)) and tprt > 0.05:
            drift.append(f"tprt_compute_regression={tprt} > 0.05")
        ppl = roi.get("anchor_ppl_delta")
        if isinstance(ppl, (int, float)) and ppl > 0.10:
            drift.append(f"anchor_ppl_delta={ppl} > 0.10")
        waste = roi.get("waste")
        if isinstance(waste, (int, float)) and waste > 0.20:
            drift.append(f"waste={waste} > 0.20")
        if drift:
            return {
                "blocked": True,
                "verdict": verdict,
                "reason": "ROI PROMOTE failed threshold re-check: " + "; ".join(drift),
            }
        return None
    return {
        "blocked": True,
        "verdict": verdict or "MISSING",
        "reason": (
            f"ROI verdict {verdict or 'MISSING'} blocks promotion "
            "(RFC-012: INCONCLUSIVE/REJECT never promotes)"
        ),
    }


def wilson_ci(passes: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (deterministic).

    Returns (lo, hi) in [0, 1]. n <= 0 returns (0.0, 1.0) — maximum
    uncertainty, never a fake tight band.
    """
    if n <= 0:
        return (0.0, 1.0)
    p = passes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def ci_non_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """True when interval a sits strictly above interval b (no shared band)."""
    return a[0] > b[1]


def _counts(rec: dict[str, Any]) -> tuple[int, int]:
    return int(rec.get("passed") or 0), int(rec.get("total") or 0)


def category_anchor_check(
    anchor_levels: dict[str, float],
    candidate_by_domain: dict[str, float],
    anchor_tol: float = 0.05,
    loss_weight: float = 1.0,
) -> dict[str, Any]:
    """Check per-domain candidate scores against incumbent anchor levels.

    anchor_levels: domain -> incumbent mean score.
    candidate_by_domain: domain -> candidate mean score.
    anchor_tol: allowed regression tolerance per domain.
    loss_weight: asymmetric penalty multiplier for total severity.

    Returns dict with passed, violations, severity, total_loss, max_loss.
    """
    violations: list[str] = []
    total_loss = 0.0
    max_loss = 0.0
    for domain, anchor in anchor_levels.items():
        cand_score = candidate_by_domain.get(domain)
        if cand_score is None:
            continue
        deficit = anchor - anchor_tol - cand_score
        if deficit > 0:
            violations.append(domain)
            total_loss += deficit
            max_loss = max(max_loss, deficit)
    severity = total_loss * loss_weight
    passed = len(violations) == 0
    if not passed:
        logger.warning(
            "anchor check FAILED: domains=%s severity=%.4f total_loss=%.4f",
            violations,
            severity,
            total_loss,
        )
    else:
        logger.info("anchor check passed: no domain violations")
    return {
        "passed": passed,
        "violations": violations,
        "severity": severity,
        "total_loss": total_loss,
        "max_loss": max_loss,
    }


def gate_promotion(
    candidate: dict[str, Any],
    incumbent: dict[str, Any] | None,
    floor: dict[str, Any] | None = None,
    min_n: int | None = None,
    z: float = WILSON_Z,
    roi: dict[str, Any] | None = None,
    anchor_levels: dict[str, float] | None = None,
    candidate_by_domain: dict[str, float] | None = None,
    anchor_tol: float = 0.05,
    anchor_loss_weight: float = 1.0,
) -> dict[str, Any]:
    """Decide promotion from counts via Wilson CI non-overlap (#134).

    candidate/incumbent: records carrying at least passed/total (a point
    pass_rate alone degrades to the #82 regression check with a loud log —
    never a silent downgrade). floor: optional E-2 noise-floor record
    {passed, total} — the candidate must ALSO clear the floor band's upper
    bound, so a "better than incumbent" adapter still cannot promote below
    the measured capability floor. min_n: pre-registered sample size
    (E-3 table, default MIN_N) — a round evaluated on fewer tasks is
    underpowered and can never promote (fail-closed) — n=0 included, so a
    record with no counts can neither auto-promote as a first round nor
    slip into the point-regression fallback (MV-004, #134). z: Wilson
    z-quantile (default 95% two-sided). Returns the decision dict consumed by the
    flywheel registry entry.
    """
    if min_n is None:
        min_n = MIN_N
    cand_p, cand_n = _counts(candidate)
    cand_ci = wilson_ci(cand_p, cand_n, z=z)
    decision: dict[str, Any] = {
        "gate_mode": "wilson",
        "candidate_ci": [round(cand_ci[0], 4), round(cand_ci[1], 4)],
        "promoted": False,
        "reason": "",
    }
    if cand_n < min_n:
        decision["gate_mode"] = "underpowered"
        decision["min_n"] = min_n
        decision["reason"] = (
            f"candidate n={cand_n} below the pre-registered n={min_n} "
            f"(E-3 table) — underpowered, cannot promote"
        )
        logger.warning(
            "gate DISCARDED: candidate n=%d below pre-registered n=%d "
            "(E-3) — underpowered, no promotion (#134)",
            cand_n,
            min_n,
        )
        return decision
    if incumbent is None:
        decision["promoted"] = True
        decision["reason"] = "no incumbent — first round promotes by default"
        logger.info("gate: no incumbent — first round promotes by default")
        return decision
    inc_p, inc_n = _counts(incumbent)
    if inc_n <= 0 or cand_n <= 0:
        cand_rate = float(candidate.get("pass_rate") or 0.0)
        inc_rate = float(incumbent.get("pass_rate") or 0.0)
        decision["gate_mode"] = "regression-fallback"
        decision["promoted"] = cand_rate >= inc_rate
        decision["reason"] = (
            f"counts unavailable (candidate n={cand_n}, incumbent n={inc_n}) "
            f"— degraded to #82 point regression check {cand_rate:.4f} vs "
            f"{inc_rate:.4f}"
        )
        # RFC-012 3a (#179): the fallback must not bypass the ROI veto —
        # a point-comparison promotion still consults the verdict.
        veto = roi_veto(roi)
        if veto is not None:
            decision["roi_veto"] = veto
            decision["promoted"] = False
            decision["reason"] = (
                decision["reason"] + f"; blocked by ROI: {veto['reason']}"
            )
            logger.warning(
                "gate DISCARDED (regression-fallback): ROI verdict %s blocks "
                "promotion (#179)",
                veto["verdict"],
            )
            return decision
        logger.warning(
            "gate: Wilson CI unavailable (n=%d/%d) — DEGRADED to point "
            "regression check %.4f vs %.4f (register repeat data for the "
            "statistical gate, #134)",
            cand_n,
            inc_n,
            cand_rate,
            inc_rate,
        )
        return decision
    inc_ci = wilson_ci(inc_p, inc_n, z=z)
    decision["incumbent_ci"] = [round(inc_ci[0], 4), round(inc_ci[1], 4)]
    if inc_n < min_n:
        decision["gate_mode"] = "underpowered"
        decision["min_n"] = min_n
        decision["reason"] = (
            f"incumbent n={inc_n} below the pre-registered n={min_n} "
            f"(E-3 table) — comparison underpowered, cannot promote"
        )
        logger.warning(
            "gate DISCARDED: incumbent n=%d below pre-registered n=%d "
            "(E-3) — underpowered comparison (#134)",
            inc_n,
            min_n,
        )
        return decision
    if floor is not None and _counts(floor)[1] > 0:
        floor_ci = wilson_ci(*_counts(floor), z=z)
        decision["floor_ci"] = [round(floor_ci[0], 4), round(floor_ci[1], 4)]
        if not ci_non_overlap(cand_ci, floor_ci):
            decision["reason"] = (
                f"candidate CI {decision['candidate_ci']} does not clear the "
                f"E-2 floor band {decision['floor_ci']}"
            )
            logger.warning(
                "gate DISCARDED: candidate CI %s overlaps the E-2 floor band "
                "%s — adapter at the capability floor (#134)",
                decision["candidate_ci"],
                decision["floor_ci"],
            )
            return decision
    if ci_non_overlap(cand_ci, inc_ci):
        veto = roi_veto(roi)
        if veto is not None:
            decision["roi_veto"] = veto
            decision["reason"] = (
                f"statistical gate passed ({decision['candidate_ci']} > "
                f"{decision['incumbent_ci']}) but blocked by ROI: {veto['reason']}"
            )
            logger.warning(
                "gate DISCARDED: statistical gate passed but ROI verdict %s "
                "blocks promotion (#170 RFC-012 3a)",
                veto["verdict"],
            )
            return decision
        if anchor_levels and candidate_by_domain:
            anchor_result = category_anchor_check(
                anchor_levels, candidate_by_domain,
                anchor_tol=anchor_tol, loss_weight=anchor_loss_weight,
            )
            decision["anchor_check"] = anchor_result
            if not anchor_result["passed"]:
                decision["reason"] = (
                    f"statistical gate passed but anchor violations: "
                    f"{anchor_result['violations']} "
                    f"(severity={anchor_result['severity']:.4f})"
                )
                logger.warning(
                    "gate DISCARDED: anchor violations %s severity=%.4f",
                    anchor_result["violations"],
                    anchor_result["severity"],
                )
                return decision
        decision["promoted"] = True
        decision["reason"] = (
            f"candidate CI {decision['candidate_ci']} strictly above "
            f"incumbent CI {decision['incumbent_ci']}"
        )
        logger.info(
            "gate PROMOTED: candidate CI %s > incumbent CI %s (#134)",
            decision["candidate_ci"],
            decision["incumbent_ci"],
        )
        return decision
    decision["reason"] = (
        f"candidate CI {decision['candidate_ci']} overlaps incumbent CI "
        f"{decision['incumbent_ci']} — statistically indistinguishable"
    )
    logger.warning(
        "gate DISCARDED: candidate CI %s overlaps incumbent CI %s — "
        "no statistically separable improvement (#134)",
        decision["candidate_ci"],
        decision["incumbent_ci"],
    )
    return decision


def next_claims_id(registry_path: Path) -> str:
    """Next sequential CL-0NN id from the claims registry (C-1 discipline)."""
    max_id = 0
    if registry_path.is_file():
        for line in registry_path.read_text(encoding="utf-8").splitlines():
            m = CLAIMS_ROW_RE.match(line)
            if m:
                max_id = max(max_id, int(m.group(1)))
    return f"CL-{max_id + 1:03d}"


def append_claims_row(
    registry_path: Path,
    *,
    claim: str,
    evidence: str,
    status: str = "verified",
    date: str | None = None,
) -> dict[str, str]:
    """Append one promotion/rejection row to the claims registry (#134).

    Register-before-use (C-1): every promotion or rejection decision gets
    a row with the run ids in the evidence chain. Appends a single table
    line — the registry keeps refuted/rejected rows forever (never
    deleted). Raises FileNotFoundError when the registry does not exist:
    an absent registry is a setup error, not silently skippable.
    """
    if not registry_path.is_file():
        raise FileNotFoundError(f"claims registry not found: {registry_path}")
    row_id = next_claims_id(registry_path)
    today = date or datetime.now(UTC).date().isoformat()
    row = f"| {row_id} | {today} | {claim} | {evidence} | {status} | {today} |"
    text = registry_path.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text += "\n"
    registry_path.write_text(text + row + "\n", encoding="utf-8")
    logger.info("claims registry: appended %s (%s)", row_id, status)
    return {"id": row_id, "row": row}


def load_floor_band(path: Path) -> dict[str, Any]:
    """Load an E-2 noise-floor band record from JSON ({passed, total, ...}).

    The floor docs live as markdown in fusion-eval; the gate consumes the
    machine-readable JSON export of the majority-vote baseline (repeat-3).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("passed", "total"):
        if key not in data:
            raise ValueError(f"floor band {path} missing {key!r}")
    return data


def _permutation_p(
    inc_scores: list[float],
    cand_scores: list[float],
    seed: int = 0,
    n_perms: int = 10000,
) -> float:
    """Two-sided paired sign-flip permutation test on score differences."""
    n = min(len(inc_scores), len(cand_scores))
    if n < 2:
        return 1.0
    diffs = [cand_scores[i] - inc_scores[i] for i in range(n)]
    observed = abs(sum(diffs) / n)
    if observed == 0.0:
        return 1.0
    rng = random.Random(seed)
    count = 0
    for _ in range(n_perms):
        perm_mean = abs(sum(d * rng.choice([-1, 1]) for d in diffs) / n)
        if perm_mean >= observed:
            count += 1
    return (count + 1) / (n_perms + 1)


def gate_promotion_continuous(
    incumbent_scores: list[float],
    candidate_scores: list[float],
    alpha: float = 0.05,
    seed: int = 0,
    min_n: int = 4,
    anchor_levels: dict[str, float] | None = None,
    candidate_by_domain: dict[str, float] | None = None,
    anchor_tol: float = 0.05,
    anchor_loss_weight: float = 1.0,
) -> dict[str, Any]:
    """Promotion gate for continuous scores via paired permutation test.

    When adapter evaluation produces continuous scores (reward mean, task
    completion quality) rather than binary pass/fail, a permutation test
    is more powerful than Wilson CI on proportions.

    Same anchor veto as gate_promotion: after the statistical gate passes,
    per-domain anchor checks verify no domain regresses.

    Returns decision dict compatible with gate_promotion.
    """
    n = min(len(incumbent_scores), len(candidate_scores))
    decision: dict[str, Any] = {
        "gate_mode": "permutation",
        "promoted": False,
        "reason": "",
        "n": n,
    }
    if n < min_n:
        decision["gate_mode"] = "underpowered"
        decision["min_n"] = min_n
        decision["reason"] = (
            f"n={n} below minimum {min_n} for continuous gate — underpowered"
        )
        logger.warning("continuous gate DISCARDED: n=%d < min_n=%d", n, min_n)
        return decision

    inc_mean = sum(incumbent_scores[:n]) / n
    cand_mean = sum(candidate_scores[:n]) / n
    delta = cand_mean - inc_mean
    p = _permutation_p(incumbent_scores, candidate_scores, seed=seed)
    decision["delta"] = round(delta, 6)
    decision["p"] = round(p, 6)
    decision["incumbent_mean"] = round(inc_mean, 6)
    decision["candidate_mean"] = round(cand_mean, 6)

    if p >= alpha:
        decision["reason"] = f"p={p:.6f} >= alpha={alpha} — not significant"
        logger.warning("continuous gate DISCARDED: p=%.6f >= alpha=%.3f", p, alpha)
        return decision

    if delta <= 0:
        decision["reason"] = f"significant but delta={delta:.4f} <= 0 — regression"
        logger.warning("continuous gate DISCARDED: delta=%.4f <= 0", delta)
        return decision

    if anchor_levels and candidate_by_domain:
        anchor_result = category_anchor_check(
            anchor_levels, candidate_by_domain,
            anchor_tol=anchor_tol, loss_weight=anchor_loss_weight,
        )
        decision["anchor_check"] = anchor_result
        if not anchor_result["passed"]:
            decision["reason"] = (
                f"permutation gate passed (delta={delta:.4f}, p={p:.6f}) "
                f"but anchor violations: {anchor_result['violations']}"
            )
            logger.warning(
                "continuous gate DISCARDED: anchor violations %s",
                anchor_result["violations"],
            )
            return decision

    decision["promoted"] = True
    decision["reason"] = (
        f"candidate mean {cand_mean:.4f} > incumbent {inc_mean:.4f} "
        f"(delta={delta:.4f}, p={p:.6f} < alpha={alpha})"
    )
    logger.info(
        "continuous gate PROMOTED: delta=%.4f p=%.6f < alpha=%.3f",
        delta, p, alpha,
    )
    return decision
