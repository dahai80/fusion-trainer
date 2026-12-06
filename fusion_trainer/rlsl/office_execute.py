"""Execution-based office reward (issue #133 pilot).

Gap: reward_office_xlsx validates a produced FILE referenced by path, but a
GRPO rollout never produces a file — the completion is text. This module
closes the loop deterministically: the completion emits an action JSON
({"ops": [...]}), the reward materializes the fusion-bench OfficeTask
workspace, applies the ops with openpyxl, and grades via OfficeTask.grade()
(the same validators the office-bench pre/post runs use). Same input ->
same reward, no model in the scoring path (Rule 5).

Op schema (deterministic applier, english-only):
    {"ops": [
      {"op": "new_workbook", "path": "budget.xlsx", "sheets": ["Budget"]},
      {"op": "write_cells", "file": "sales.xlsx", "sheet": "Sales",
       "cells": {"B6": "=SUM(B2:B5)"}},
      {"op": "rename_sheet", "file": "data.xlsx", "sheet": "Data",
       "new_name": "Revenue"},
      {"op": "add_sheet", "file": "sales.xlsx", "name": "Summary"}
    ]}

"file" defaults to the task's result_file. Strict-formula tasks stay honest:
writing numeric constants violates formula_policy=strict at grade time, so
reward hacking (typing the number) scores 0 exactly as office-bench would.

Prompt shape comes from build_office_samples(): instruction + workspace file
listing + the action schema, so the model knows the contract before rollout.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_ACTION_SCHEMA = (
    'Reply with ONLY one JSON object: {"ops": [ ... ]}. Supported ops:\n'
    '- {"op": "write_cells", "file": "<xlsx>", "sheet": "<name>", '
    '"cells": {"<cell>": "<value or =formula>"}}\n'
    '- {"op": "rename_sheet", "file": "<xlsx>", "sheet": "<old>", "new_name": "<new>"}\n'
    '- {"op": "add_sheet", "file": "<xlsx>", "name": "<new sheet>"}\n'
    '- {"op": "new_workbook", "path": "<new xlsx>", "sheets": ["<sheet>", ...]}\n'
    '- {"op": "write_paragraphs", "file": "<docx>", "paragraphs": ["<text>" or '
    '{"text": "<text>", "bold": true}, ...]}\n'
    '- {"op": "new_document", "path": "<new docx>", "paragraphs": [...]}\n'
    '- {"op": "add_slide", "file": "<pptx>", "title": "<title>", "body": ["<line>", ...]}\n'
    '- {"op": "set_slide_title", "file": "<pptx>", "slide": <1-based index>, "title": "<new>"}\n'
    '- {"op": "new_presentation", "path": "<new pptx>", "slides": [{"title": "<t>", '
    '"body": ["<line>", ...]}, ...]}\n'
    '- {"op": "read_cells", "file": "<xlsx>", "sheet": "<name>", '
    '"cells": ["<ref or range>"...]} (cap 32 resolved cells)'
)

# watch-40 round-5 candidate (arXiv 2611.26069 SheetAlign stage isolation):
# 2-field emission — declare WHERE before WHAT. Opt-in per arm via
# build_office_samples(stage_split=True); the reward verifies the declared
# target against the ops (fail-visible detail feeds #154 repair rounds).
_STAGE_SPLIT_SCHEMA = (
    "First declare the target you will operate on, then the ops:\n"
    '{"target": {"file": "<file you will edit>", "sheet": "<sheet if xlsx>"}, "ops": [ ... ]}\n'
    "The target must name the file (and sheet) your ops actually touch. "
    "If you need a value from another sheet, name THAT sheet as the target "
    "you inspected and reference it in your ops."
)

_TARGET_MISMATCH = (
    "stage_split: declared target {file!r} does not match ops file {ops_file!r}"
)


def extract_target(completion: str) -> dict[str, Any] | None:
    """Pull the declared target block out of the last JSON object (watch-40
    2-field emission). Returns None when absent — same tolerance contract
    as extract_ops."""
    text = completion.strip()
    candidates: list[str] = []
    fence = re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidates.extend(fence)
    candidates.extend(_json_object_spans(text))
    for cand in reversed(candidates):
        cand = cand.strip()
        if not cand.startswith("{"):
            continue
        try:
            data = json.loads(cand)
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("target"), dict):
            return data["target"]
    return None


def _op_file(op: dict[str, Any]) -> str:
    return str(op.get("file", "") or op.get("path", ""))


def _verify_target(target: dict[str, Any], ops: list[dict[str, Any]]) -> str:
    """Deterministic target-vs-ops consistency check (Rule 5). Empty string
    on match; the failure string is the reward detail (and the #154 turn-2
    prompt material). Only checks what is declared: file must match the
    first file-touching op; sheet must match when both declare one."""
    ops_files = {_op_file(op) for op in ops} - {""}
    declared_file = str(target.get("file", "") or "")
    if ops_files and declared_file and declared_file not in ops_files:
        return _TARGET_MISMATCH.format(
            file=declared_file, ops_file=sorted(ops_files)[0]
        )
    declared_sheet = str(target.get("sheet", "") or "")
    if declared_sheet:
        ops_sheets = {str(op.get("sheet", "")) for op in ops if op.get("sheet")}
        if ops_sheets and declared_sheet not in ops_sheets:
            return f"stage_split: declared sheet {declared_sheet!r} not touched by ops {sorted(ops_sheets)}"
    return ""


_ALLOWED_OPS = (
    "new_workbook",
    "write_cells",
    "rename_sheet",
    "add_sheet",
    "write_paragraphs",
    "new_document",
    "add_slide",
    "set_slide_title",
    "new_presentation",
    "read_cells",
)


def _contained_path(workspace: Path, name: str) -> Path:
    # Path-traversal guard (Sleeper Cell review, 2603.03371): an ops JSON
    # with "../x.xlsx" must never escape the reward workspace. Resolve and
    # reject anything outside it before any file is touched.
    joined = workspace / name
    resolved = joined.resolve()
    root = workspace.resolve()
    if not resolved.is_relative_to(root):
        logger.warning("office_execute rejected path escape: %r", name)
        raise ValueError(f"path escapes workspace: {name!r}")
    return joined


def _json_object_spans(text: str) -> list[str]:
    """Extract complete top-level {...} spans via a brace-depth scan.

    The old greedy regex (\\{.*\\}) collapsed multi-object completions
    (e.g. two bare ops separated by a markdown rule) into one invalid
    candidate. A string-aware depth scan returns each object separately.
    """
    spans: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                spans.append(text[start : i + 1])
                start = -1
    return spans


def extract_ops(completion: str) -> list[dict[str, Any]] | None:
    """Pull the ops list out of the last JSON object in the completion.

    Tolerates surrounding prose/fences (finds the {...} spans and
    tries the last-first). No parsable ops JSON -> None (distinct from an
    empty ops list, which is a parse success with no actions). Both score
    reward 0 (fail-visible) on the reward path.
    """
    text = completion.strip()
    candidates: list[str] = []
    fence = re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidates.extend(fence)
    candidates.extend(_json_object_spans(text))
    for cand in reversed(candidates):
        cand = cand.strip()
        if not cand.startswith("{"):
            continue
        try:
            data = json.loads(cand)
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("ops"), list):
            return [op for op in data["ops"] if isinstance(op, dict)]
        # Bare single-op objects ({"op": "write_cells", ...}) are accepted
        # as a one-op list — live GRPO rounds (#148) showed the merged
        # office model emits this style; rejecting it zeroed every reward.
        if isinstance(data, dict) and isinstance(data.get("op"), str):
            logger.info("office_execute: bare single-op object accepted")
            return [data]
    logger.info(
        "office_execute: no parsable ops JSON in completion (len=%d head=%r)",
        len(text),
        text[:200],
    )
    return None


def _get_task(task_id: str) -> Any:
    try:
        from fusion_bench.office_bench.tasks import OFFICE_TASKS
    except ImportError as exc:
        # CI installs only published deps; fusion-bench is a workspace
        # sibling. Fail-visible: reward 0.0 with a loud log, never a crash
        # inside the engine's GRPO callback thread.
        raise ValueError(f"fusion_bench unavailable: {exc}") from exc
    for task in OFFICE_TASKS:
        if task.task_id == task_id:
            return task
    raise ValueError(f"unknown office task_id: {task_id!r}")


def _open_wb(path: Path):
    import openpyxl

    return openpyxl.load_workbook(path)


def _paragraphs(op: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize the paragraphs arg: strings -> {"text": s, "bold": False}."""
    raw = op.get("paragraphs")
    if not isinstance(raw, list) or not raw:
        raise ValueError("paragraphs must be a non-empty list")
    out: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            out.append({"text": item, "bold": False})
        elif isinstance(item, dict) and item.get("text"):
            out.append({"text": str(item["text"]), "bold": bool(item.get("bold"))})
        else:
            raise ValueError(f"bad paragraph entry: {item!r}")
    return out


def _new_docx(path: Path, paragraphs: list[dict[str, Any]]) -> None:
    import docx

    d = docx.Document()
    for p in paragraphs:
        para = d.add_paragraph(p["text"])
        if p["bold"]:
            for run in para.runs:
                run.bold = True
    d.save(path)


def _slide_shapes(slide: Any, title: str, body: list[str]) -> None:
    slide.shapes.title.text = title
    if body:
        slide.placeholders[1].text = "\n".join(body)


def _new_pptx(path: Path, slides: list[dict[str, Any]]) -> None:
    from pptx import Presentation

    prs = Presentation()
    if not slides:
        raise ValueError("new_presentation needs slides")
    for entry in slides:
        if not isinstance(entry, dict) or not entry.get("title"):
            raise ValueError(f"bad slide entry: {entry!r}")
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        _slide_shapes(
            slide, str(entry["title"]), [str(b) for b in (entry.get("body") or [])]
        )
    prs.save(path)


_READ_CELLS_CAP = 32


def _read_cells(file_path: Path, sheet_name: str, cells: list) -> dict[str, Any]:
    """Stage A inspect op (watch-40 round-5, arXiv 2611.26069): read the
    declared cells (refs or A1-style ranges, capped at 32 resolved cells)
    from one sheet into a deterministic record. Read-only — the workbook
    is never saved by this op."""
    import openpyxl
    from openpyxl.utils import get_column_letter, range_boundaries

    if not sheet_name:
        raise ValueError("read_cells needs sheet")
    refs: list[str] = []
    for spec in cells:
        spec = str(spec)
        if ":" in spec:
            min_col, min_row, max_col, max_row = range_boundaries(spec)
            for row in range(min_row, max_row + 1):
                for col in range(min_col, max_col + 1):
                    refs.append(f"{get_column_letter(col)}{row}")
        else:
            refs.append(spec)
        if len(refs) > _READ_CELLS_CAP:
            break
    refs = refs[:_READ_CELLS_CAP]
    if not refs:
        raise ValueError("read_cells needs cells")
    wb = openpyxl.load_workbook(file_path, data_only=True)
    if sheet_name not in wb.sheetnames:
        raise ValueError(f"read_cells: no sheet {sheet_name!r} in {file_path.name}")
    ws = wb[sheet_name]
    values = {ref: ws[ref].value for ref in refs}
    logger.info(
        "office_execute read_cells file=%s sheet=%s refs=%d",
        file_path.name,
        sheet_name,
        len(values),
    )
    return {"file": file_path.name, "sheet": sheet_name, "values": values}


def apply_ops(
    workspace: Path, ops: list[dict[str, Any]], default_file: str
) -> list[dict[str, Any]]:
    """Apply the deterministic op list inside the workspace. Unknown op or
    missing required key raises — the caller turns any failure into 0.0.
    Returns the read_cells records in op order (empty list when the ops
    never inspect) — the round-5 episode-record hook for repair prompts
    and Stage B observation loops."""
    import openpyxl

    reads: list[dict[str, Any]] = []
    for op in ops:
        kind = str(op.get("op", ""))
        if kind not in _ALLOWED_OPS:
            raise ValueError(f"unknown op: {kind!r}")
        if kind == "new_workbook":
            path = _contained_path(workspace, str(op.get("path", "") or default_file))
            if path.exists():
                raise ValueError(f"new_workbook target exists: {path.name}")
            wb = openpyxl.Workbook()
            sheets = [str(s) for s in (op.get("sheets") or [])]
            if not sheets:
                raise ValueError("new_workbook needs sheets")
            wb.remove(wb.active)
            for name in sheets:
                wb.create_sheet(title=name)
            wb.save(path)
            logger.info(
                "office_execute op new_workbook path=%s sheets=%s", path.name, sheets
            )
            continue
        if kind == "new_document":
            path = _contained_path(workspace, str(op.get("path", "") or default_file))
            if path.exists():
                raise ValueError(f"new_document target exists: {path.name}")
            _new_docx(path, _paragraphs(op))
            logger.info("office_execute op new_document path=%s", path.name)
            continue
        if kind == "new_presentation":
            path = _contained_path(workspace, str(op.get("path", "") or default_file))
            if path.exists():
                raise ValueError(f"new_presentation target exists: {path.name}")
            _new_pptx(path, op.get("slides") or [])
            logger.info("office_execute op new_presentation path=%s", path.name)
            continue
        file_name = str(op.get("file", "") or default_file)
        target = _contained_path(workspace, file_name)
        if kind == "read_cells":
            reads.append(
                _read_cells(target, str(op.get("sheet", "")), op.get("cells") or [])
            )
            continue
        if kind in ("write_paragraphs", "add_slide", "set_slide_title"):
            if not target.is_file():
                raise FileNotFoundError(f"office file not found: {file_name}")
            if file_name.endswith(".docx"):
                import docx

                d = docx.Document(target)
                if kind == "write_paragraphs":
                    for p in _paragraphs(op):
                        para = d.add_paragraph(p["text"])
                        if p["bold"]:
                            for run in para.runs:
                                run.bold = True
                else:
                    raise ValueError(f"op {kind} not valid for docx")
                d.save(target)
            elif file_name.endswith(".pptx"):
                from pptx import Presentation

                prs = Presentation(target)
                if kind == "add_slide":
                    title = str(op.get("title", ""))
                    if not title:
                        raise ValueError("add_slide needs title")
                    slide = prs.slides.add_slide(prs.slide_layouts[1])
                    _slide_shapes(
                        slide, title, [str(b) for b in (op.get("body") or [])]
                    )
                elif kind == "set_slide_title":
                    idx = int(op.get("slide", 0))
                    title = str(op.get("title", ""))
                    if idx < 1 or idx > len(prs.slides) or not title:
                        raise ValueError(
                            f"set_slide_title needs slide 1..{len(prs.slides)} + title"
                        )
                    prs.slides[idx - 1].shapes.title.text = title
                else:
                    raise ValueError(f"op {kind} not valid for pptx")
                prs.save(target)
            else:
                raise ValueError(f"op {kind} not valid for file: {file_name}")
            logger.info("office_execute op %s file=%s", kind, file_name)
            continue
        wb = _open_wb(target)
        if kind == "write_cells":
            ws = wb[str(op.get("sheet", ""))]
            cells = op.get("cells")
            if not isinstance(cells, dict) or not cells:
                raise ValueError("write_cells needs cells dict")
            for ref, value in cells.items():
                ws[str(ref)] = value
        elif kind == "rename_sheet":
            old = str(op.get("sheet", ""))
            new = str(op.get("new_name", ""))
            if not old or not new:
                raise ValueError("rename_sheet needs sheet + new_name")
            wb[old].title = new
        elif kind == "add_sheet":
            name = str(op.get("name", ""))
            if not name:
                raise ValueError("add_sheet needs name")
            wb.create_sheet(title=name)
        wb.save(_contained_path(workspace, file_name))
        logger.info("office_execute op %s file=%s", kind, file_name)
    return reads


def office_execute_reward_detail(
    sample: dict, completion: str, args: dict
) -> tuple[float, str]:
    """Materialize -> apply ops -> grade via the office-bench validator,
    returning (reward, detail). detail carries the failure reason (unknown
    op, apply error, grade note) verbatim — trainer#154 repair episodes
    build turn-2 prompts from it. Empty string on pass with no note."""
    task_id = str(args.get("task_id") or sample.get("task_id") or "")
    if not task_id:
        logger.warning("office_execute: no task_id in args/sample — reward 0.0")
        return 0.0, "no task_id in args/sample"
    try:
        task = _get_task(task_id)
    except ValueError as exc:
        logger.warning("office_execute: %s — reward 0.0", exc)
        return 0.0, str(exc)
    if bool(args.get("partial_credit")) or bool(sample.get("partial_credit")):
        # bench PR#136 opt-in rubric-lite (watch-39, arXiv 2606.10956):
        # fraction of satisfied validator checks instead of flat 0 — a
        # GRPO gradient when only some criteria fail. Off by default; the
        # reward args carry the flag so binary arms stay byte-identical.
        task = dataclasses.replace(
            task, validator_args={**task.validator_args, "partial_credit": True}
        )
        logger.info("office_execute task=%s partial_credit reward enabled", task_id)
    ops = extract_ops(completion)
    if not ops:
        logger.warning("office_execute task=%s: no ops — reward 0.0", task_id)
        return 0.0, "no parsable ops in completion"
    if bool(args.get("stage_split")) or bool(sample.get("stage_split")):
        # watch-40 2-field emission (SheetAlign stage isolation): the arm
        # must declare its target before the ops; the declaration is
        # verified deterministically against the ops. Mismatch = 0.0 with
        # the blame string as detail (#154 turn-2 material).
        target = extract_target(completion)
        if target is None:
            logger.warning(
                "office_execute task=%s: stage_split target missing — reward 0.0",
                task_id,
            )
            return 0.0, "stage_split: no target block in completion"
        mismatch = _verify_target(target, ops)
        if mismatch:
            logger.warning("office_execute task=%s: %s — reward 0.0", task_id, mismatch)
            return 0.0, mismatch
        logger.info("office_execute task=%s stage_split target verified", task_id)
    try:
        with tempfile.TemporaryDirectory(prefix="ft-office-execute-") as tmp:
            workspace = Path(tmp)
            task.materialize(workspace)
            reads = apply_ops(workspace, ops, task.result_file)
            if reads:
                logger.info("office_execute task=%s read records=%s", task_id, reads)
            score, note = task.grade(workspace)
    except Exception as exc:
        logger.warning("office_execute task=%s failed (%s) — reward 0.0", task_id, exc)
        return 0.0, f"{type(exc).__name__}: {exc}"
    score = float(score)
    if (
        reads
        and score < 1.0
        and (bool(args.get("read_feedback")) or bool(sample.get("read_feedback")))
    ):
        # watch-40 Stage A payoff (round-5 design note): surface what the
        # ops actually read into the reward detail — the trainer#154
        # repair round builds turn-2 prompts from detail verbatim, so the
        # model sees the inspected ground truth next to its wrong write
        # ("you read A1=4500 and wrote 500"). Deterministic, capped.
        # Opt-in via reward args; default arms keep byte-identical detail.
        note = _append_read_feedback(str(note or ""), reads)
    logger.info("office_execute task=%s reward=%.1f note=%s", task_id, score, note)
    return score, str(note or "")


_READ_FEEDBACK_CAP = 240


def _append_read_feedback(note: str, reads: list[dict[str, Any]]) -> str:
    """Compact deterministic read summary: file!sheet: A1=<v>, B2=<v>."""
    parts: list[str] = []
    for rec in reads:
        values = rec.get("values") or {}
        rendered = ", ".join(f"{ref}={values[ref]!r}" for ref in sorted(values))
        parts.append(f"{rec.get('file', '?')}!{rec.get('sheet', '?')}: {rendered}")
    summary = " | reads " + " ; ".join(parts)
    if len(summary) > _READ_FEEDBACK_CAP:
        summary = summary[:_READ_FEEDBACK_CAP] + "..."
    return f"{note}{summary}" if note else summary.lstrip(" |")


def office_execute_reward(sample: dict, completion: str, args: dict) -> float:
    """Materialize -> apply ops -> grade via the office-bench validator.

    Any failure (no ops, unknown op, bad file, grade error) is 0.0 with a
    loud log — never a fabricated pass. Score is the task validator's 0/1.
    """
    return office_execute_reward_detail(sample, completion, args)[0]


def build_office_samples(
    task_ids: list[str] | None = None,
    app: str | None = None,
    partial_credit: bool = False,
    stage_split: bool = False,
) -> list[dict[str, Any]]:
    """Build GRPO prompt samples for office tasks (issue #133 pilot).

    Each sample: {"prompt": instruction + workspace listing + action schema,
    "task_id", "reward": {"plugin": "office_execute", "args": {"task_id"}}}.
    The workspace listing is rendered deterministically from seed_files
    (materialized to a throwaway dir so the listing matches reality).
    partial_credit (watch-39 action 1, bench PR#136): opt the arm into
    rubric-lite rewards via the reward args — default off keeps the
    binary round-3 arm byte-identical.
    stage_split (watch-40 round-5 candidate, arXiv 2611.26069): 2-field
    emission — the prompt requires a declared target before ops and the
    reward verifies target-vs-ops consistency. Default off.
    """
    from fusion_bench.office_bench.tasks import OFFICE_TASKS

    tasks = OFFICE_TASKS
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t.task_id in wanted]
        missing = wanted - {t.task_id for t in tasks}
        if missing:
            raise ValueError(f"unknown office task ids: {sorted(missing)}")
    if app:
        tasks = [t for t in tasks if t.app == app]
    samples: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ft-office-prompt-") as tmp:
        for task in tasks:
            workspace = Path(tmp) / task.task_id
            workspace.mkdir()
            task.materialize(workspace)
            listing = "\n".join(
                f"- {p.relative_to(workspace)}"
                for p in sorted(workspace.rglob("*"))
                if p.is_file()
            )
            schema = _ACTION_SCHEMA + (
                "\n\n" + _STAGE_SPLIT_SCHEMA if stage_split else ""
            )
            prompt = (
                f"{task.instruction}\n\n"
                f"Workspace files:\n{listing or '(empty workspace)'}\n\n"
                f"{schema}\n\n"
                "Output rules: reply with ONE single JSON object "
                + (
                    '{"target": {...}, "ops": [...]}. '
                    if stage_split
                    else '{"ops": [...]}. '
                )
                + "Do not copy the schema lines, no bullets, no placeholders like "
                "<xlsx>, no explanation, no thinking blocks. Real file/sheet/cell "
                "values only. Start your reply with { and end with }."
            )
            samples.append(
                {
                    "prompt": prompt,
                    "task_id": task.task_id,
                    "reward": {
                        "plugin": "office_execute",
                        "args": {
                            "task_id": task.task_id,
                            **({"partial_credit": True} if partial_credit else {}),
                            **({"stage_split": True} if stage_split else {}),
                        },
                    },
                }
            )
            logger.info("office sample built task=%s app=%s", task.task_id, task.app)
    return samples
