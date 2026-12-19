from __future__ import annotations

from pathlib import Path

import typer

from .runner import JointRunner

joint_app = typer.Typer(
    name="joint",
    help="Reversible joint prompt and adapter optimization",
    no_args_is_help=True,
)


@joint_app.command("validate")
def validate(
    spec: Path = typer.Option(..., "--spec", help="Joint experiment spec JSON"),
    allow_model_download: bool = typer.Option(False, "--allow-model-download"),
):
    result = JointRunner(spec, Path("."), client=None).validate(
        allow_model_download=allow_model_download
    )
    typer.echo(f"Valid joint spec: {result['base_model']} @ {result['model_snapshot']}")


@joint_app.command("run")
def run(
    spec: Path = typer.Option(..., "--spec", help="Joint experiment spec JSON"),
    output_dir: Path = typer.Option(..., "--output-dir"),
    resume: bool = typer.Option(False, "--resume"),
    approve_real_model: bool = typer.Option(False, "--approve-real-model"),
    expected_model_id: str = typer.Option("", "--expected-model-id"),
    allow_model_download: bool = typer.Option(False, "--allow-model-download"),
):
    if not approve_real_model:
        raise typer.BadParameter("real joint execution requires --approve-real-model")
    if not expected_model_id:
        raise typer.BadParameter("real joint execution requires --expected-model-id")
    result = JointRunner(spec, output_dir).run(
        resume=resume,
        approve_real_model=approve_real_model,
        expected_model_id=expected_model_id,
        allow_model_download=allow_model_download,
    )
    typer.echo(
        f"Joint run {result['status']}; committed round {result['committed_round']}"
    )
