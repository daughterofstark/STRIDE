"""Explicit source/environment snapshots; no trajectory generation or analysis."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from importlib import metadata
from pathlib import Path

from .provenance import runtime_record

_IGNORED = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv", "node_modules"}
_SENSITIVE_NAMES = {".env", ".netrc", ".pypirc", "credentials", "id_rsa", "id_ed25519"}
_SECRET = re.compile(rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|(?:password|api_key|access_token)\s*[=:]\s*['\"][^'\"\s]{12,}['\"]", re.IGNORECASE)
_DATA_SUFFIXES = {".xtc", ".trr", ".tpr", ".gro", ".pdb", ".dcd", ".nc"}


def archive_environment(source_dir: str | Path, output_file: str | Path) -> Path:
    """Snapshot a declared POVME source tree and current package versions.

    Credentials, symlinks, trajectory formats and caches are never copied.
    Known exclusions are listed; an obvious embedded secret aborts the export.
    This records the current environment, not a reconstructed historical one.
    """

    source = Path(source_dir).expanduser().resolve()
    output = Path(output_file).expanduser().resolve()
    if not source.is_dir() or output.exists() or output.is_relative_to(source):
        raise ValueError("source must be a directory and output a new ZIP outside that directory")
    payload: dict[str, bytes] = {}
    excluded = []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if any(part in _IGNORED for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"source contains a symlink; review before export: {relative}")
        if not path.is_file():
            continue
        if any(part.startswith(".") and part not in {".github", ".gitignore", ".gitattributes", ".editorconfig"}
               for part in relative.parts):
            excluded.append(relative.as_posix())
            continue
        if path.name in _SENSITIVE_NAMES or path.suffix.lower() in _DATA_SUFFIXES or path.suffix == ".pyc" or path.name == ".DS_Store":
            excluded.append(relative.as_posix())
            continue
        if path.stat().st_size > 10*1024*1024:
            raise ValueError(f"source file exceeds 10 MiB; review before export: {relative}")
        data = path.read_bytes()
        if _SECRET.search(data):
            raise ValueError(f"possible embedded credential in {relative}; no archive written")
        payload["SOURCE/"+relative.as_posix()] = data
    if not any(name.endswith(".py") for name in payload):
        raise ValueError("source contains no Python modules")
    if sum(map(len, payload.values())) > 100*1024*1024:
        raise ValueError("source snapshot exceeds 100 MiB; review scope before export")
    packages = sorted(
        ({"name": dist.metadata.get("Name", "unknown"), "version": dist.version}
         for dist in metadata.distributions()), key=lambda row: (row["name"].lower(), row["version"]),
    )
    payload["ENVIRONMENT.json"] = (json.dumps({
        "stage": "environment_snapshot", "runtime": runtime_record(), "installed_distributions": packages,
        "note": "Current interpreter only; not a Conda solver lock or a historical environment reconstruction.",
    }, indent=2, sort_keys=True)+"\n").encode()
    manifest = {
        "purpose": "povme_source_and_current_environment_snapshot",
        "source_root": str(source), "excluded_files": excluded,
        "cache_directories_excluded": sorted(_IGNORED),
        "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                  for name, data in sorted(payload.items())},
        "limitations": "Review exclusions for required runtime data. Package versions are not a complete OS/Conda environment lock. Obvious-secret scan is not a security guarantee.",
    }
    payload["MANIFEST.json"] = (json.dumps(manifest, indent=2, sort_keys=True)+"\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    handle = output.open("xb")
    try:
        with handle, zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, data in sorted(payload.items()):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                bundle.writestr(info, data)
    except Exception:
        output.unlink(missing_ok=True)
        raise
    return output
