from pathlib import Path

from fusion_trainer.joint.spec import load_spec


def test_pinned_smoke_fixture_is_repository_relative():
    test_dir = Path(__file__).parent
    spec_path = test_dir / "fixtures" / "p7_joint_smoke_spec.json"
    assert spec_path.is_file()
    for name in (
        "test_joint_evaluation.py",
        "test_joint_prompt_stage.py",
        "test_joint_runner.py",
        "test_joint_spec.py",
    ):
        source = (test_dir / name).read_text()
        assert "Path(__file__).parent" in source
        assert "/Users/dahai" not in source
    spec = load_spec(spec_path)
    assert len(spec["prompt_train"]) == 8
    assert len(spec["adapter_train"]) == 8
    assert len(spec["joint_select"]) == 32
    assert len(spec["anchor"]) == 4
