#!/usr/bin/env python3
"""Prepare the recorded DENV1 example from three topology/trajectory pairs.

This checks input identity and writes configuration files only. It never runs
POVME, computes correlations, or reads historical result tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

import yaml

EXAMPLE = Path(__file__).resolve().parent / "denv1"
RUN_IDS = ("run_1", "run_2", "run_3")


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _expected_identity() -> dict[int, str]:
    with (EXAMPLE / "residue_identity.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {int(row["file_resid"]): row["resname"] for row in rows}
    if len(expected) != 236 or len(rows) != len(expected):
        raise ValueError("the DENV1 reference identity must have 236 unique residue IDs")
    with (EXAMPLE / "coordinates.csv").open(newline="") as handle:
        mapping = list(csv.DictReader(handle))
    mapped_ids = [int(row["file_resid"]) for row in mapping]
    if len(mapping) != len(expected) or set(mapped_ids) != set(expected):
        raise ValueError("the DENV1 coordinate map and reference identity differ")
    return expected


def _check_run(config, run, expected: dict[int, str]) -> dict:
    import MDAnalysis as mda

    from mechanism.workflow.executor import _apply_residue_numbering

    universe = mda.Universe(str(run.topology), str(run.trajectories[0]))
    try:
        _apply_residue_numbering(
            universe, run.topology, config.preprocessing.residue_numbering
        )
        protein = universe.select_atoms(config.preprocessing.protein_selection)
        observed = [(int(r.resid), str(r.resname)) for r in protein.residues]
        observed_ids = [resid for resid, _ in observed]
        if len(observed_ids) != len(set(observed_ids)):
            raise ValueError(f"{run.identifier}: duplicate protein residue IDs")
        observed_dict = dict(observed)
        if observed_dict != expected:
            missing = sorted(set(expected) - set(observed_dict))
            extra = sorted(set(observed_dict) - set(expected))
            renamed = sorted(
                resid for resid in set(expected) & set(observed_dict)
                if expected[resid] != observed_dict[resid]
            )
            raise ValueError(
                f"{run.identifier}: topology does not match the recorded DENV1 construct; "
                f"missing IDs={missing[:8]}, extra IDs={extra[:8]}, "
                f"different residue names={renamed[:8]}"
            )
        if not universe.select_atoms(config.preprocessing.alignment_selection).n_atoms:
            raise ValueError(f"{run.identifier}: alignment selection is empty")
        reference = universe.select_atoms(config.pocket.reference_selection)
        observed_reference = [(int(r.resid), str(r.resname)) for r in reference.residues]
        if sorted(observed_reference) != [(51, "HIS"), (75, "ASP"), (135, "SER")]:
            raise ValueError(f"{run.identifier}: reference selection must be HIS51/ASP75/SER135")
        universe.trajectory[0]
        return {
            "id": run.identifier,
            "protein_residues": len(observed),
            "trajectory_frames": len(universe.trajectory),
            "sampled_frames": len(range(0, len(universe.trajectory), config.preprocessing.frame_stride)),
            "topology_sha256": _sha256(run.topology),
            "reference": observed_reference,
        }
    finally:
        universe.trajectory.close()


def prepare(args: argparse.Namespace) -> Path:
    from mechanism.workflow.schema import load_workflow_config
    from mechanism.workflow.validation import validate_workflow_config

    destination = args.output_dir.expanduser().resolve()
    if destination.exists():
        raise ValueError(f"output directory already exists: {destination}")
    if not math.isfinite(args.frame_interval_ps) or args.frame_interval_ps <= 0:
        raise ValueError("--frame-interval-ps must be finite and positive")
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be positive")
    source = json.loads((EXAMPLE / "source.json").read_text())
    for name in ("coordinates.csv", "residue_identity.csv", "preset.yaml"):
        if _sha256(EXAMPLE / name) != source["example_files_sha256"][name]:
            raise ValueError(f"the recorded DENV1 example resource has changed: {name}")
    expected = _expected_identity()
    preset = yaml.safe_load((EXAMPLE / "preset.yaml").read_text())
    preset["runs"] = [
        {
            "id": run_id,
            "topology": str(topology.expanduser().resolve()),
            "trajectory": str(trajectory.expanduser().resolve()),
        }
        for run_id, topology, trajectory in zip(RUN_IDS, args.topology, args.trajectory)
    ]
    preset["preprocessing"].update(
        alignment_mode=args.alignment_mode,
        residue_numbering=args.residue_numbering,
        frame_interval_ps=args.frame_interval_ps,
        frame_stride=args.frame_stride,
    )
    preset["pocket"]["povme_executable"] = str(args.povme_executable.expanduser().resolve())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".denv1-prepare-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "prepared"
        staging.mkdir()
        shutil.copyfile(EXAMPLE / "coordinates.csv", staging / "coordinates.csv")
        hierarchy = files("mechanism").joinpath("configs/denv_hierarchy.yaml")
        hierarchy_bytes = hierarchy.read_bytes()
        if sha256(hierarchy_bytes).hexdigest() != source["hierarchy_config_sha256"]:
            raise ValueError("the installed hierarchy differs from the recorded DENV1 preset")
        (staging / "hierarchy.yaml").write_bytes(hierarchy_bytes)
        config_path = staging / "DENV1_stride.yaml"
        config_path.write_text(yaml.safe_dump(preset, sort_keys=False))
        config = load_workflow_config(config_path)
        result = validate_workflow_config(config, require_povme=True)
        if not result.valid:
            raise ValueError("; ".join(result.errors))
        checks = [_check_run(config, run, expected) for run in config.runs]
        manifest = {
            "purpose": "recorded_denv1_input_preparation_only",
            "analysis_executed": False,
            "reference_source": source,
            "prepared_files": {
                name: _sha256(staging / name)
                for name in ("DENV1_stride.yaml", "coordinates.csv", "hierarchy.yaml")
            },
            "runs": checks,
            "limits": [
                "First-frame readability and topology identities checked; atom-order compatibility remains the user's responsibility.",
                "Trajectory contents are not hashed here; stride plan/run records their hashes.",
                "No periodic-image repair, convergence assessment, or statistical validation is performed.",
                "This preset is specific to the recorded 236-residue DENV1 construct.",
            ],
        }
        (staging / "preparation_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        if destination.exists():
            raise ValueError(f"output directory already exists: {destination}")
        staging.rename(destination)
    return destination / "DENV1_stride.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", type=Path, nargs=3, required=True, metavar="FILE")
    parser.add_argument("--trajectory", type=Path, nargs=3, required=True, metavar="FILE")
    parser.add_argument("--povme-executable", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-interval-ps", type=float, required=True)
    parser.add_argument("--frame-stride", type=int, default=20)
    parser.add_argument(
        "--alignment-mode", required=True,
        choices=("per_frame", "use_supplied_fitted_trajectory"),
    )
    parser.add_argument("--residue-numbering", choices=("raw_gro", "parsed"), default="raw_gro")
    args = parser.parse_args(argv)
    try:
        config = prepare(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"PREPARATION ERROR: {exc}\n")
    print("Verified the recorded DENV1 residue identities and readable inputs in all three runs.")
    print(f"Wrote {config}")
    print("No pocket or effect analysis was run. Next:")
    print(f'stride validate --config "{config}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
