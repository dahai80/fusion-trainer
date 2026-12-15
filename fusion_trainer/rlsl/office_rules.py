# Rules-endpoint office reward plugin (office-api /v1/rewards/check, office#91).
# Instead of a bespoke per-task validator (office_execute -> OfficeTask.grade),
# this plugin posts the candidate file to the office-api deterministic rule
# scorer and uses its score as the GRPO reward. One scorer shared by
# fusion-bench (eval) and fusion-trainer (reward) removes eval/train drift.
# Doctrine identical to office_execute: any failure path is 0.0 with a loud
# log and a blame detail — never a fabricated pass. HTTP client is stdlib
# urllib only (office consolidation W4 doctrine).
import json
import logging
import tempfile
import urllib.request
from pathlib import Path
from uuid import uuid4

from .office_execute import _get_task, apply_ops, extract_ops

logger = logging.getLogger(__name__)

DEFAULT_ENDPOINT = "http://127.0.0.1:11492"
_TIMEOUT_SECONDS = 30


def office_rules_reward_detail(
    sample: dict, completion: str, args: dict
) -> tuple[float, str]:
    """Materialize task workspace -> apply completion ops -> score the result
    file via the office-api rules endpoint. Returns (reward, detail); detail
    names the failing rule ids / integrity verdict for trainer#154-style
    turn-2 repair prompts. Empty string on a clean pass."""
    task_id = str(args.get("task_id") or sample.get("task_id") or "")
    if not task_id:
        logger.warning("office_rules: no task_id in args/sample — reward 0.0")
        return 0.0, "no task_id in args/sample"
    rules = args.get("rules") or []
    if not rules:
        logger.warning("office_rules task=%s: empty rules — reward 0.0", task_id)
        return 0.0, "no rules in reward args"
    ops = extract_ops(completion)
    if not ops:
        logger.warning("office_rules task=%s: no ops — reward 0.0", task_id)
        return 0.0, "no parsable ops in completion"
    endpoint = str(args.get("endpoint") or DEFAULT_ENDPOINT).rstrip("/")
    fmt = str(args.get("fmt") or "xlsx")
    try:
        task = _get_task(task_id)
        with tempfile.TemporaryDirectory(prefix="ft-office-rules-") as tmp:
            workspace = Path(tmp)
            task.materialize(workspace)
            apply_ops(workspace, ops, task.result_file)
            result_path = workspace / str(task.result_file)
            if not result_path.exists():
                logger.warning(
                    "office_rules task=%s: result file missing: %s — reward 0.0",
                    task_id,
                    task.result_file,
                )
                return 0.0, f"result file missing: {task.result_file}"
            content = result_path.read_bytes()
        score, detail = _score_via_endpoint(
            endpoint, fmt, content, rules, str(args.get("base_sha256") or "")
        )
    except Exception as exc:
        logger.warning("office_rules task=%s failed (%s) — reward 0.0", task_id, exc)
        return 0.0, f"{type(exc).__name__}: {exc}"
    logger.info(
        "office_rules task=%s reward=%.1f detail=%s", task_id, score, detail
    )
    return score, detail


def office_rules_reward(sample: dict, completion: str, args: dict) -> float:
    """Registry entry: float-only wrapper around the detail variant."""
    return office_rules_reward_detail(sample, completion, args)[0]


def _score_via_endpoint(
    endpoint: str, fmt: str, content: bytes, rules: list, base_sha256: str
) -> tuple[float, str]:
    """POST multipart to /v1/rewards/check; translate the response into
    (score, detail). Endpoint/HTTP failures raise — the caller turns them
    into a loud 0.0."""
    fields: dict[str, str] = {"fmt": fmt, "rules": json.dumps(list(rules))}
    if base_sha256:
        fields["base_sha256"] = base_sha256
    boundary = uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    parts.append(
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="candidate.xlsx"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n".encode()
        + content
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        f"{endpoint}/v1/rewards/check",
        data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_TIMEOUT_SECONDS) as resp:
        payload = json.loads(resp.read().decode())
    integrity = payload.get("integrity") or {}
    if not integrity.get("opens", False):
        # office#91 contract: unopenable candidate = score 0.0, rules skipped
        logger.warning("office_rules: integrity fails: %s", integrity)
        return 0.0, "integrity: candidate does not open"
    results = payload.get("results") or []
    failing = sorted({str(r.get("id")) for r in results if not r.get("pass")})
    score = float(payload.get("score", 0.0))
    detail = "failed rules: " + ",".join(failing) if failing else ""
    return score, detail
