from typer.testing import CliRunner

from fusion_trainer.cli import app


def test_joint_validate_resolves_without_model_or_training(tmp_path, monkeypatch):
    calls = []

    class Runner:
        def __init__(self, spec_path, output_dir, **kwargs):
            calls.append((spec_path, output_dir, kwargs))

        def validate(self, allow_model_download=False):
            calls.append({"validate": allow_model_download})
            return {"status": "valid", "base_model": "model", "model_snapshot": "snapshot"}

    monkeypatch.setattr("fusion_trainer.joint.cli.JointRunner", Runner)
    result = CliRunner().invoke(app, ["joint", "validate", "--spec", "spec.json"])
    assert result.exit_code == 0
    assert calls[-1] == {"validate": False}
    assert len(calls) == 2


def test_joint_run_forwards_approval_identity_and_resume(tmp_path, monkeypatch):
    captured = {}

    class Runner:
        def __init__(self, spec_path, output_dir, **kwargs):
            captured["init"] = (str(spec_path), str(output_dir))

        def run(self, **kwargs):
            captured["run"] = kwargs
            return {"status": "completed_accepted", "committed_round": 1}

    monkeypatch.setattr("fusion_trainer.joint.cli.JointRunner", Runner)
    result = CliRunner().invoke(
        app,
        [
            "joint", "run", "--spec", "spec.json", "--output-dir", str(tmp_path / "out"),
            "--resume", "--approve-real-model", "--expected-model-id", "model",
            "--allow-model-download",
        ],
    )
    assert result.exit_code == 0
    assert captured["run"] == {
        "resume": True,
        "approve_real_model": True,
        "expected_model_id": "model",
        "allow_model_download": True,
    }


def test_joint_run_requires_explicit_approval_before_runner(tmp_path, monkeypatch):
    called = False

    class Runner:
        def __init__(self, *args, **kwargs):
            nonlocal called
            called = True

    monkeypatch.setattr("fusion_trainer.joint.cli.JointRunner", Runner)
    result = CliRunner().invoke(app, ["joint", "run", "--spec", "spec.json", "--output-dir", str(tmp_path / "out")])
    assert result.exit_code != 0
    assert not called
