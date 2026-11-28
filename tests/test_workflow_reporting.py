"""Report/provenance exports must not depend on original trajectory paths."""

import hashlib
import json
import platform
import shutil
from zipfile import ZipFile

import pytest
from test_workflow import _write_execution_fixture

from mechanism.workflow.cli import main
from mechanism.workflow.environment import archive_environment
from mechanism.workflow.executor import execute_workflow
from mechanism.workflow.provenance import runtime_record, sha256
from mechanism.workflow.report import WorkflowReportError, build_report
from mechanism.workflow.schema import load_workflow_config
from mechanism.workflow.summary import summarize_to_downstream_dataset


def test_runtime_names_interpreter_and_package_separately():
    record = runtime_record()
    assert record["python"] == platform.python_version()
    assert "mechanism_package_version" in record
    assert "provenance.py" in record["workflow_source_sha256"]


def test_source_snapshot_excludes_credentials_and_checks_hashes(tmp_path):
    source = tmp_path / "povme"
    source.mkdir()
    (source / "povme.py").write_text("print('source')\n")
    (source / ".env").write_text("secret environment")
    output = archive_environment(source, tmp_path / "snapshot.zip")
    with ZipFile(output) as bundle:
        manifest = json.loads(bundle.read("MANIFEST.json"))
        assert ".env" in manifest["excluded_files"]
        assert "SOURCE/.env" not in bundle.namelist()
        for name, record in manifest["files"].items():
            assert hashlib.sha256(bundle.read(name)).hexdigest() == record["sha256"]
    before = sha256(output)
    with pytest.raises(ValueError, match="new ZIP"):
        archive_environment(source, output)
    assert sha256(output) == before


def test_source_snapshot_rejects_embedded_secret(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "povme.py").write_text("-----BEGIN PRIVATE KEY-----\n")
    output = tmp_path / "refused.zip"
    with pytest.raises(ValueError, match="possible embedded credential"):
        archive_environment(source, output)
    assert not output.exists()


def test_report_works_after_relocation_without_original_inputs(tmp_path):
    config = load_workflow_config(_write_execution_fixture(tmp_path))
    execute_workflow(config, tmp_path / "effects")
    summarize_to_downstream_dataset(config, tmp_path / "effects", tmp_path / "dataset")
    execution = json.loads((tmp_path / "effects/workflow_execution.json").read_text())
    summary = json.loads((tmp_path / "dataset/replicate_aggregation_manifest.json").read_text())
    export = json.loads((tmp_path / "dataset/downstream_export_manifest.json").read_text())
    assert execution["stage_provenance"]["stage"] == "execute"
    assert summary["stage_provenance"]["stage"] == "summarize"
    assert export["stage_provenance"]["stage"] == "export"
    shutil.rmtree(tmp_path / "inputs")
    config.source_path.unlink()
    effects, dataset = tmp_path / "moved-effects", tmp_path / "moved-dataset"
    (tmp_path / "effects").rename(effects)
    (tmp_path / "dataset").rename(dataset)
    before = {p: sha256(p) for root in (effects, dataset) for p in root.rglob("*") if p.is_file()}
    output = tmp_path / "report"
    assert main(["report", "--dataset", str(dataset), "--run-effects", str(effects), "--output", str(output)]) == 0
    assert (output / "report.html").read_text().count("data:image/png;base64,") == 4
    manifest = json.loads((output / "report_manifest.json").read_text())
    assert manifest["scientific_values_recalculated"] is False
    for name, digest in manifest["artifacts"].items():
        assert sha256(output / name) == digest
    assert all(sha256(path) == digest for path, digest in before.items())
    with pytest.raises(WorkflowReportError, match="new directory"):
        build_report(dataset, effects, output)
    profile = dataset / summary["profile_path"]
    profile.write_text(profile.read_text()+"\n")
    with pytest.raises(WorkflowReportError, match="hash mismatch"):
        build_report(dataset, effects, tmp_path / "tampered-report")
    assert not (tmp_path / "tampered-report").exists()
