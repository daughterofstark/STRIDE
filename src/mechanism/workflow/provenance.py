"""Provenance manifests for declared trajectory workflows."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from .schema import WorkflowConfig
from .validation import ValidationResult


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(repo_root: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def runtime_record(*, repo_root: Path | None = None) -> dict[str, Any]:
    """Describe the interpreter, installed packages and code at this stage."""

    root = repo_root or Path(__file__).resolve().parents[3]
    return {
        "python": platform.python_version(),
        "python_full_version": sys.version,
        "python_executable": sys.executable,
        "mechanism_package_version": _version("mechanism"),
        "mechanism_commit": _git_value(root, "rev-parse", "HEAD"),
        "mechanism_git_status": _git_value(root, "status", "--porcelain"),
        "packages": {name: _version(name) for name in (
            "MDAnalysis", "numpy", "pandas", "scipy", "matplotlib", "PyYAML",
        )},
        "workflow_source_sha256": {
            path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))
        },
    }


def build_manifest(
    config: WorkflowConfig,
    validation: ValidationResult,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build a deterministic provenance record without executing analysis."""

    root = repo_root or Path(__file__).resolve().parents[3]
    files: dict[str, dict[str, str]] = {
        "workflow_config": {
            "path": str(config.source_path),
            "sha256": sha256(config.source_path),
        }
    }
    for run in config.runs:
        files[f"runs/{run.identifier}/topology"] = {
            "path": str(run.topology),
            "sha256": sha256(run.topology) if run.topology.is_file() else "unavailable",
        }
        for index, trajectory in enumerate(run.trajectories):
            files[f"runs/{run.identifier}/trajectories/{index}"] = {
                "path": str(trajectory),
                "sha256": sha256(trajectory) if trajectory.is_file() else "unavailable",
            }
    if config.hierarchy_config is not None:
        files["hierarchy_config"] = {
            "path": str(config.hierarchy_config),
            "sha256": sha256(config.hierarchy_config)
            if config.hierarchy_config.is_file()
            else "unavailable",
        }
    if config.pocket.povme_executable is not None:
        files["povme_executable"] = {
            "path": str(config.pocket.povme_executable),
            "sha256": sha256(config.pocket.povme_executable)
            if config.pocket.povme_executable.is_file()
            else "unavailable",
        }

    return {
        "manifest_version": 1,
        "purpose": "workflow_plan_not_scientific_output",
        "workflow": config.canonical_dict(),
        "validation": {
            "valid": validation.valid,
            "errors": list(validation.errors),
            "warnings": list(validation.warnings),
        },
        "files": dict(sorted(files.items())),
        "runtime": runtime_record(repo_root=root),
    }


def write_manifest(manifest: dict[str, Any], output_dir: str | Path) -> Path:
    """Serialize a plan manifest deterministically."""

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "workflow_provenance.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path
