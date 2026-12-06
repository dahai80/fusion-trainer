"""Tests for the execution-based office reward (issue #133 pilot)."""

import json

import pytest

fusion_bench = pytest.importorskip(
    "fusion_bench", reason="workspace sibling, absent in CI"
)

from fusion_trainer.rlsl.office_execute import (
    apply_ops,
    build_office_samples,
    extract_ops,
    office_execute_reward,
    office_execute_reward_detail,
)
from fusion_trainer.rlsl.reward_plugins import get_reward_fn


def _ops_json(ops):
    return "```json\n" + json.dumps({"ops": ops}) + "\n```"


def test_extract_ops_from_fenced_json():
    ops = extract_ops(
        'prose before\n```json\n{"ops": [{"op": "add_sheet", "name": "S"}]}\n```'
    )
    assert ops == [{"op": "add_sheet", "name": "S"}]


def test_extract_ops_none_on_garbage():
    assert extract_ops("no json here at all") is None
    assert extract_ops('{"other": 1}') is None
    assert extract_ops("") is None


def test_extract_ops_empty_ops_list_is_parse_success():
    assert extract_ops('{"ops": []}') == []
    assert extract_ops('```json\n{"ops": []}\n```') == []


def test_extract_ops_accepts_bare_single_op():
    ops = extract_ops('{"op": "write_cells", "file": "a.xlsx", "cells": {}}')
    assert ops == [{"op": "write_cells", "file": "a.xlsx", "cells": {}}]


def test_extract_ops_prefers_ops_list_over_bare_op():
    ops = extract_ops('{"ops": [{"op": "add_sheet", "name": "S"}], "op": "x"}')
    assert ops == [{"op": "add_sheet", "name": "S"}]


def test_apply_ops_write_formula_and_grade(tmp_path):
    task = None
    from fusion_bench.office_bench.tasks import OFFICE_TASKS

    task = next(t for t in OFFICE_TASKS if t.task_id == "xlsx-total-formula")
    task.materialize(tmp_path)
    ops = [
        {
            "op": "write_cells",
            "file": "sales.xlsx",
            "sheet": "Sales",
            "cells": {"B6": "=SUM(B2:B5)"},
        }
    ]
    apply_ops(tmp_path, ops, task.result_file)
    score, note = task.grade(tmp_path)
    assert score == 1.0, note


def test_reward_hack_numeric_constant_scores_zero(tmp_path):
    from fusion_bench.office_bench.tasks import OFFICE_TASKS

    task = next(t for t in OFFICE_TASKS if t.task_id == "xlsx-total-formula")
    completion = _ops_json(
        [
            {
                "op": "write_cells",
                "file": "sales.xlsx",
                "sheet": "Sales",
                "cells": {"B6": 65},
            }
        ]
    )
    reward = office_execute_reward(
        {"task_id": task.task_id}, completion, {"task_id": task.task_id}
    )
    assert reward == 0.0


def test_reward_full_pass_rename(tmp_path):
    completion = _ops_json(
        [
            {
                "op": "rename_sheet",
                "file": "data.xlsx",
                "sheet": "Data",
                "new_name": "Revenue",
            }
        ]
    )
    reward = office_execute_reward(
        {"task_id": "xlsx-rename-sheet"},
        completion,
        {"task_id": "xlsx-rename-sheet"},
    )
    assert reward == 1.0


def test_reward_fail_visible_paths():
    assert office_execute_reward({}, "junk", {"task_id": "xlsx-total-formula"}) == 0.0
    assert (
        office_execute_reward({"task_id": "x"}, "junk", {"task_id": "no-such-task"})
        == 0.0
    )
    assert office_execute_reward({"task_id": "x"}, "junk", {}) == 0.0


def test_plugin_registered():
    assert get_reward_fn("office_execute") is office_execute_reward


def test_build_office_samples_xlsx_only():
    samples = build_office_samples(app="spreadsheet")
    assert len(samples) == 12
    for s in samples:
        assert s["prompt"].startswith("Open ") or s["prompt"].startswith("Create ")
        assert "Workspace files:" in s["prompt"]
        assert '"ops"' in s["prompt"]
        assert s["reward"]["plugin"] == "office_execute"
        assert s["task_id"]


def test_build_office_samples_unknown_id_raises():
    with pytest.raises(ValueError):
        build_office_samples(task_ids=["nope"])


def test_reward_docx_write_paragraphs(tmp_path):
    completion = _ops_json(
        [
            {
                "op": "write_paragraphs",
                "file": "report.docx",
                "paragraphs": ["Recommendations", "Pilot succeeded."],
            }
        ]
    )
    reward = office_execute_reward(
        {"task_id": "docx-add-section"},
        completion,
        {"task_id": "docx-add-section"},
    )
    assert reward == 1.0


def test_reward_docx_new_document(tmp_path):
    completion = _ops_json(
        [
            {
                "op": "new_document",
                "path": "notes.docx",
                "paragraphs": [
                    "Meeting Notes",
                    "Budget approved for 2027.",
                    "Owners assigned.",
                ],
            }
        ]
    )
    reward = office_execute_reward(
        {"task_id": "docx-create-meeting-notes"},
        completion,
        {"task_id": "docx-create-meeting-notes"},
    )
    assert reward == 1.0


def test_reward_pptx_add_slide_with_body(tmp_path):
    completion = _ops_json(
        [
            {
                "op": "add_slide",
                "file": "deck.pptx",
                "title": "Timeline",
                "body": ["Q1", "Q2"],
            }
        ]
    )
    reward = office_execute_reward(
        {"task_id": "pptx-agenda-body"},
        completion,
        {"task_id": "pptx-agenda-body"},
    )
    assert reward == 1.0


def test_reward_pptx_set_slide_title(tmp_path):
    completion = _ops_json(
        [{"op": "set_slide_title", "file": "deck.pptx", "slide": 2, "title": "Plan"}]
    )
    reward = office_execute_reward(
        {"task_id": "pptx-retitle"}, completion, {"task_id": "pptx-retitle"}
    )
    assert reward == 1.0


def test_reward_pptx_new_presentation(tmp_path):
    completion = _ops_json(
        [
            {
                "op": "new_presentation",
                "path": "review.pptx",
                "slides": [
                    {"title": "Review"},
                    {"title": "Metrics"},
                    {"title": "Outlook"},
                ],
            }
        ]
    )
    reward = office_execute_reward(
        {"task_id": "pptx-new-deck"}, completion, {"task_id": "pptx-new-deck"}
    )
    assert reward == 1.0


def test_reward_docx_wrong_text_scores_zero(tmp_path):
    completion = _ops_json(
        [
            {
                "op": "write_paragraphs",
                "file": "report.docx",
                "paragraphs": ["Recommendations", "Pilot failed."],
            }
        ]
    )
    reward = office_execute_reward(
        {"task_id": "docx-add-section"},
        completion,
        {"task_id": "docx-add-section"},
    )
    assert reward == 0.0


def test_build_office_samples_all_apps():
    samples = build_office_samples()
    assert len(samples) == 32
    apps = {s["task_id"].split("-")[0] for s in samples}
    assert {"xlsx", "docx", "pptx"} <= apps


def test_reward_detail_pass_includes_note():
    from fusion_trainer.rlsl.office_execute import office_execute_reward_detail

    completion = _ops_json(
        [
            {
                "op": "rename_sheet",
                "file": "data.xlsx",
                "sheet": "Data",
                "new_name": "Revenue",
            }
        ]
    )
    reward, detail = office_execute_reward_detail(
        {"task_id": "xlsx-rename-sheet"}, completion, {"task_id": "xlsx-rename-sheet"}
    )
    assert reward == 1.0
    assert detail


def test_reward_detail_failure_includes_error():
    from fusion_trainer.rlsl.office_execute import office_execute_reward_detail

    completion = _ops_json([{"op": "frobnicate"}])
    reward, detail = office_execute_reward_detail(
        {"task_id": "xlsx-rename-sheet"}, completion, {"task_id": "xlsx-rename-sheet"}
    )
    assert reward == 0.0
    assert "unknown op" in detail


def test_reward_detail_no_ops_includes_reason():
    from fusion_trainer.rlsl.office_execute import office_execute_reward_detail

    reward, detail = office_execute_reward_detail(
        {"task_id": "xlsx-rename-sheet"}, "not json", {"task_id": "xlsx-rename-sheet"}
    )
    assert reward == 0.0
    assert detail


def test_apply_ops_rejects_path_traversal(tmp_path):
    ops = [{"op": "new_workbook", "path": "../escaped.xlsx", "sheets": ["S"]}]
    with pytest.raises(ValueError, match="path escapes workspace"):
        apply_ops(tmp_path, ops, "out.xlsx")
    assert not (tmp_path.parent / "escaped.xlsx").exists()


def test_apply_ops_rejects_file_traversal(tmp_path):
    ops = [
        {
            "op": "write_cells",
            "file": "../../evil.xlsx",
            "sheet": "S",
            "cells": {"A1": 1},
        }
    ]
    with pytest.raises(ValueError, match="path escapes workspace"):
        apply_ops(tmp_path, ops, "out.xlsx")


def test_partial_credit_reward_fraction():
    # watch-39 action 1 (bench PR#136): the reward-args flag opts the arm
    # into rubric-lite grading. docx-add-section has two checks
    # (required_sections "Recommendations" + "Pilot succeeded."); landing
    # one of the two scores 0.5 instead of a flat 0. Default (no flag)
    # stays 0.0.
    completion = _ops_json(
        [
            {
                "op": "write_paragraphs",
                "file": "report.docx",
                "paragraphs": ["Recommendations", "We will extend in January."],
            }
        ]
    )
    args = {"task_id": "docx-add-section"}
    assert (
        office_execute_reward({"task_id": "docx-add-section"}, completion, args) == 0.0
    )
    args_pc = {"task_id": "docx-add-section", "partial_credit": True}
    reward = office_execute_reward({"task_id": "docx-add-section"}, completion, args_pc)
    assert reward == 0.5


def test_build_office_samples_partial_credit_flag():
    default_samples = build_office_samples(task_ids=["docx-add-section"])
    assert "partial_credit" not in default_samples[0]["reward"]["args"]
    pc_samples = build_office_samples(
        task_ids=["docx-add-section"], partial_credit=True
    )
    assert pc_samples[0]["reward"]["args"]["partial_credit"] is True


def _target_ops_json(target, ops):
    return "```json\n" + json.dumps({"target": target, "ops": ops}) + "\n```"


def test_extract_target_block():
    from fusion_trainer.rlsl.office_execute import extract_target

    completion = _target_ops_json(
        {"file": "data.xlsx", "sheet": "Data"},
        [
            {
                "op": "rename_sheet",
                "file": "data.xlsx",
                "sheet": "Data",
                "new_name": "Revenue",
            }
        ],
    )
    assert extract_target(completion) == {"file": "data.xlsx", "sheet": "Data"}
    # Legacy single-field emission still parses (target optional).
    assert (
        extract_target(
            _ops_json(
                [
                    {
                        "op": "write_cells",
                        "file": "a.xlsx",
                        "sheet": "S",
                        "cells": {"A1": 1},
                    }
                ]
            )
        )
        is None
    )


def test_stage_split_target_match_passes():
    completion = _target_ops_json(
        {"file": "data.xlsx", "sheet": "Data"},
        [
            {
                "op": "rename_sheet",
                "file": "data.xlsx",
                "sheet": "Data",
                "new_name": "Revenue",
            }
        ],
    )
    reward = office_execute_reward(
        {"task_id": "xlsx-rename-sheet"},
        completion,
        {"task_id": "xlsx-rename-sheet", "stage_split": True},
    )
    assert reward == 1.0


def test_stage_split_target_mismatch_zero_with_detail():
    from fusion_trainer.rlsl.office_execute import office_execute_reward_detail

    completion = _target_ops_json(
        {"file": "summary.docx", "sheet": "Wrong"},
        [
            {
                "op": "rename_sheet",
                "file": "data.xlsx",
                "sheet": "Data",
                "new_name": "Revenue",
            }
        ],
    )
    reward, detail = office_execute_reward_detail(
        {"task_id": "xlsx-rename-sheet"},
        completion,
        {"task_id": "xlsx-rename-sheet", "stage_split": True},
    )
    assert reward == 0.0
    assert "declared target 'summary.docx'" in detail
    assert "data.xlsx" in detail


def test_stage_split_missing_target_block_zero():
    reward = office_execute_reward(
        {"task_id": "xlsx-rename-sheet"},
        _ops_json(
            [
                {
                    "op": "rename_sheet",
                    "file": "data.xlsx",
                    "sheet": "Data",
                    "new_name": "Revenue",
                }
            ]
        ),
        {"task_id": "xlsx-rename-sheet", "stage_split": True},
    )
    assert reward == 0.0


def test_stage_split_off_keeps_legacy_behavior():
    # Without the flag a bare-ops completion grades as before (1.0).
    reward = office_execute_reward(
        {"task_id": "xlsx-rename-sheet"},
        _ops_json(
            [
                {
                    "op": "rename_sheet",
                    "file": "data.xlsx",
                    "sheet": "Data",
                    "new_name": "Revenue",
                }
            ]
        ),
        {"task_id": "xlsx-rename-sheet"},
    )
    assert reward == 1.0


def test_build_office_samples_stage_split():
    default_samples = build_office_samples(task_ids=["docx-add-section"])
    assert "stage_split" not in default_samples[0]["reward"]["args"]
    assert '"ops": [...]' in default_samples[0]["prompt"]
    ss_samples = build_office_samples(task_ids=["docx-add-section"], stage_split=True)
    assert ss_samples[0]["reward"]["args"]["stage_split"] is True
    assert '"target": {...}, "ops": [...]' in ss_samples[0]["prompt"]
    assert "declare the target" in ss_samples[0]["prompt"]


def test_read_cells_op_returns_records(tmp_path):
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active.title = "Data"
    wb.save(tmp_path / "data.xlsx")
    ops = [
        {
            "op": "write_cells",
            "file": "data.xlsx",
            "sheet": "Data",
            "cells": {"A1": 4500, "A2": "=SUM(A1:A1)"},
        },
        {
            "op": "read_cells",
            "file": "data.xlsx",
            "sheet": "Data",
            "cells": ["A1", "A2", "B2:B3"],
        },
    ]
    reads = apply_ops(tmp_path, ops, "data.xlsx")
    assert len(reads) == 1
    assert reads[0]["file"] == "data.xlsx"
    assert reads[0]["values"]["A1"] == 4500
    # Reads land in the workbook saved before the read; A1 value survives.
    import openpyxl

    wb = openpyxl.load_workbook(tmp_path / "data.xlsx")
    assert wb["Data"]["A1"].value == 4500


def test_read_cells_range_expansion_and_cap(tmp_path):
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active["A1"] = 1
    wb.active["B2"] = 2
    wb.save(tmp_path / "w.xlsx")
    ops = [
        {
            "op": "read_cells",
            "file": "w.xlsx",
            "sheet": "Sheet",
            "cells": ["A1:A2", "B2"],
        }
    ]
    reads = apply_ops(tmp_path, ops, "w.xlsx")
    assert len(reads) == 1
    assert reads[0]["sheet"] == "Sheet"
    assert reads[0]["values"]["A1"] == 1
    assert reads[0]["values"]["B2"] == 2
    assert reads[0]["values"]["A2"] is None


def test_read_cells_fail_closed(tmp_path):
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active["A1"] = 1
    wb.save(tmp_path / "w.xlsx")
    # Missing sheet raises (reward path turns it into 0.0 + detail).
    ops = [{"op": "read_cells", "file": "w.xlsx", "sheet": "Nope", "cells": ["A1"]}]
    with pytest.raises(ValueError, match="no sheet 'Nope'"):
        apply_ops(tmp_path, ops, "w.xlsx")
    # Empty cells list raises.
    with pytest.raises(ValueError, match="needs cells"):
        apply_ops(
            tmp_path,
            [{"op": "read_cells", "file": "w.xlsx", "sheet": "Sheet", "cells": []}],
            "w.xlsx",
        )
    # Unknown op stays rejected.
    with pytest.raises(ValueError, match="unknown op"):
        apply_ops(tmp_path, [{"op": "peek_cells", "file": "w.xlsx"}], "w.xlsx")


def test_read_only_op_never_saves(tmp_path):
    # read_cells on a workbook the ops never write must not create or
    # modify files — read-only contract.
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active["A1"] = 7
    wb.save(tmp_path / "w.xlsx")
    before = (tmp_path / "w.xlsx").stat().st_mtime
    apply_ops(
        tmp_path,
        [{"op": "read_cells", "file": "w.xlsx", "sheet": "Sheet", "cells": ["A1"]}],
        "w.xlsx",
    )
    assert (tmp_path / "w.xlsx").stat().st_mtime == before
    assert list(tmp_path.iterdir()) == [tmp_path / "w.xlsx"]


def test_apply_ops_returns_empty_without_reads(tmp_path):
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active.title = "Data"
    wb.save(tmp_path / "data.xlsx")
    ops = [
        {"op": "write_cells", "file": "data.xlsx", "sheet": "Data", "cells": {"A1": 1}}
    ]
    assert apply_ops(tmp_path, ops, "data.xlsx") == []


def test_read_feedback_appends_inspected_truth_on_failure(tmp_path):
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active.title = "Data"
    wb.save(tmp_path / "data.xlsx")
    completion = _ops_json(
        [
            {"op": "read_cells", "file": "data.xlsx", "sheet": "Data", "cells": ["A1"]},
            {
                "op": "write_cells",
                "file": "data.xlsx",
                "sheet": "Data",
                "cells": {"B1": 500},
            },
        ]
    )
    args = {"task_id": "xlsx-rename-sheet", "read_feedback": True}
    # xlsx-rename-sheet grades on a renamed sheet — this completion fails
    # and the detail must carry the read ground truth.
    reward, detail = office_execute_reward_detail(
        {"task_id": "xlsx-rename-sheet"}, completion, args
    )
    assert reward == 0.0
    assert "reads data.xlsx!Data: A1=" in detail


def test_read_feedback_off_keeps_detail_identical(tmp_path):
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active.title = "Data"
    wb.save(tmp_path / "data.xlsx")
    completion = _ops_json(
        [
            {"op": "read_cells", "file": "data.xlsx", "sheet": "Data", "cells": ["A1"]},
            {
                "op": "write_cells",
                "file": "data.xlsx",
                "sheet": "Data",
                "cells": {"B1": 500},
            },
        ]
    )
    _, detail = office_execute_reward_detail(
        {"task_id": "xlsx-rename-sheet"}, completion, {"task_id": "xlsx-rename-sheet"}
    )
    assert "reads" not in detail


def test_append_read_feedback_cap_and_format():
    from fusion_trainer.rlsl.office_execute import _append_read_feedback

    reads = [{"file": "w.xlsx", "sheet": "S", "values": {"A1": 1, "B2": "x"}}]
    out = _append_read_feedback("grade fail", reads)
    assert out.startswith("grade fail | reads w.xlsx!S: A1=1, B2='x'")
    long_reads = [
        {"file": "w.xlsx", "sheet": "S", "values": {f"A{i}": i for i in range(40)}}
    ]
    out2 = _append_read_feedback("", long_reads)
    assert out2.endswith("...")
    assert len(out2) <= 244
