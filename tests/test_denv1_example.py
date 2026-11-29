"""Fresh-input DENV1 preparation; synthetic coordinates, no pocket analysis."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import MDAnalysis as mda
import pytest

from mechanism.workflow.cli import main as workflow_main
from mechanism.workflow.schema import load_workflow_config

SCRIPT = Path(__file__).resolve().parents[1] / "examples/dengue_pocket/prepare_denv1_example.py"
SPEC = importlib.util.spec_from_file_location("denv1_example", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
EXAMPLE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXAMPLE)


def _gro(path: Path, identity: list[tuple[int, str]]) -> None:
    lines = ["Synthetic input-identity fixture\n", f"{len(identity):5d}\n"]
    for index, (resid, name) in enumerate(identity, 1):
        lines.append(
            f"{resid:5d}{name:<5}{'CA':>5}{index:5d}"
            f"{index * .01:8.3f}{0.:8.3f}{0.:8.3f}\n"
        )
    path.write_text("".join(lines) + "  10.00000  10.00000  10.00000\n")


def _trajectory(topology: Path, trajectory: Path) -> None:
    universe = mda.Universe(str(topology))
    try:
        universe.trajectory.ts.dt = 10.
        with mda.Writer(str(trajectory), n_atoms=universe.atoms.n_atoms) as writer:
            for frame in range(3):
                universe.trajectory.ts.time = frame * 10.
                universe.atoms.positions += frame * .01
                writer.write(universe.atoms)
    finally:
        universe.trajectory.close()


@pytest.fixture
def inputs(tmp_path):
    with (EXAMPLE.EXAMPLE / "residue_identity.csv").open(newline="") as handle:
        identity = [(int(r["file_resid"]), r["resname"]) for r in csv.DictReader(handle)]
    topologies, trajectories = [], []
    for index in range(3):
        folder = tmp_path / f"simulation-{index + 1}"
        folder.mkdir()
        topology, trajectory = folder / "protein.gro", folder / "fitted.xtc"
        _gro(topology, identity)
        _trajectory(topology, trajectory)
        topologies.append(topology)
        trajectories.append(trajectory)
    povme = tmp_path / "POVME2.py"
    povme.write_text("raise AssertionError('Preparation must never execute POVME')\n")
    return argparse.Namespace(
        topology=topologies, trajectory=trajectories, povme_executable=povme,
        output_dir=tmp_path / "prepared", frame_interval_ps=10., frame_stride=1,
        alignment_mode="use_supplied_fitted_trajectory", residue_numbering="raw_gro",
    ), identity


def _argv(args) -> list[str]:
    return [
        "--topology", *map(str, args.topology),
        "--trajectory", *map(str, args.trajectory),
        "--povme-executable", str(args.povme_executable),
        "--output-dir", str(args.output_dir),
        "--frame-interval-ps", str(args.frame_interval_ps),
        "--frame-stride", str(args.frame_stride),
        "--alignment-mode", args.alignment_mode,
        "--residue-numbering", args.residue_numbering,
    ]


def test_help_does_not_import_trajectory_or_plotting_engines():
    code = (
        "import runpy,sys;sys.modules['MDAnalysis']=None;sys.modules['matplotlib']=None;"
        "script=sys.argv[1];sys.argv=[script,'--help'];runpy.run_path(script,run_name='__main__')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPT)], capture_output=True, text=True, check=True,
    )
    assert "--topology FILE FILE FILE" in result.stdout


def test_fresh_cli_uses_only_trajectories_topologies_and_supplied_resources(inputs, capsys):
    args, _ = inputs
    before = {p: p.read_bytes() for p in [*args.topology, *args.trajectory, args.povme_executable]}
    assert EXAMPLE.main(_argv(args)) == 0
    path = args.output_dir / "DENV1_stride.yaml"
    config = load_workflow_config(path)
    assert [r.identifier for r in config.runs] == ["run_1", "run_2", "run_3"]
    assert config.preprocessing.residue_numbering == "raw_gro"
    assert config.downstream_export.coordinate_map == args.output_dir / "coordinates.csv"
    assert config.hierarchy_config == args.output_dir / "hierarchy.yaml"
    assert config.pocket.reference_time_mode == "auto_drift"
    assert config.aggregation.rho_star == .5
    assert workflow_main(["validate", "--config", str(path)]) == 0
    manifest = json.loads((args.output_dir / "preparation_manifest.json").read_text())
    assert manifest["analysis_executed"] is False
    assert [r["protein_residues"] for r in manifest["runs"]] == [236] * 3
    assert [r["trajectory_frames"] for r in manifest["runs"]] == [3] * 3
    assert [r["reference"] for r in manifest["runs"]] == [
        [[51, "HIS"], [75, "ASP"], [135, "SER"]]
    ] * 3
    assert set(p.name for p in args.output_dir.iterdir()) == {
        "DENV1_stride.yaml", "coordinates.csv", "hierarchy.yaml", "preparation_manifest.json"
    }
    assert all(p.read_bytes() == payload for p, payload in before.items())
    assert not list(args.output_dir.rglob("*correlations*"))
    assert "No pocket or effect analysis was run" in capsys.readouterr().out


def test_prepared_folder_relocates_without_repository_paths(inputs, tmp_path):
    args, _ = inputs
    path = EXAMPLE.prepare(args)
    moved = tmp_path / "relocated-example"
    shutil.move(str(path.parent), moved)
    config = load_workflow_config(moved / path.name)
    assert config.hierarchy_config == moved / "hierarchy.yaml"
    assert config.downstream_export.coordinate_map == moved / "coordinates.csv"
    assert workflow_main(["validate", "--config", str(moved / path.name)]) == 0


@pytest.mark.parametrize("change", ["missing", "extra", "renamed"])
def test_other_constructs_are_rejected_without_partial_output(inputs, change):
    args, identity = inputs
    if change == "missing":
        identity = identity[1:]
    elif change == "extra":
        identity = identity + [(187, "ALA")]
    else:
        identity = [(resid, "ALA" if resid == 51 else name) for resid, name in identity]
    _gro(args.topology[1], identity)
    _trajectory(args.topology[1], args.trajectory[1])
    with pytest.raises(ValueError, match="recorded DENV1 construct"):
        EXAMPLE.prepare(args)
    assert not args.output_dir.exists()
    assert not list(args.output_dir.parent.glob(".denv1-prepare-*"))


def test_existing_destination_is_untouched(inputs):
    args, _ = inputs
    args.output_dir.mkdir()
    sentinel = args.output_dir / "keep.txt"
    sentinel.write_text("unchanged")
    with pytest.raises(ValueError, match="already exists"):
        EXAMPLE.prepare(args)
    assert sentinel.read_text() == "unchanged"


def test_missing_input_is_reported_before_any_output(inputs):
    args, _ = inputs
    args.trajectory[2].unlink()
    with pytest.raises(ValueError, match="does not exist"):
        EXAMPLE.prepare(args)
    assert not args.output_dir.exists()


def test_unreadable_trajectory_produces_cli_error(inputs, capsys):
    args, _ = inputs
    args.trajectory[0].write_bytes(b"not an XTC")
    with pytest.raises(SystemExit) as exc:
        EXAMPLE.main(_argv(args))
    assert exc.value.code == 1
    assert "PREPARATION ERROR" in capsys.readouterr().err
    assert not args.output_dir.exists()


@pytest.mark.parametrize("interval", [0., -1., float("nan"), float("inf")])
def test_invalid_frame_spacing_is_rejected(inputs, interval):
    args, _ = inputs
    args.frame_interval_ps = interval
    with pytest.raises(ValueError, match="finite and positive"):
        EXAMPLE.prepare(args)


def test_alignment_choice_is_explicit(inputs):
    args, _ = inputs
    argv = _argv(args)
    index = argv.index("--alignment-mode")
    del argv[index:index + 2]
    with pytest.raises(SystemExit) as exc:
        EXAMPLE.main(argv)
    assert exc.value.code == 2


def test_modified_example_map_is_rejected(inputs, tmp_path, monkeypatch):
    args, _ = inputs
    copied = tmp_path / "example-resources"
    shutil.copytree(EXAMPLE.EXAMPLE, copied)
    (copied / "coordinates.csv").write_text("file_resid,canon_resid,chain,label\n")
    monkeypatch.setattr(EXAMPLE, "EXAMPLE", copied)
    with pytest.raises(ValueError, match="resource has changed: coordinates.csv"):
        EXAMPLE.prepare(args)
    assert not args.output_dir.exists()
