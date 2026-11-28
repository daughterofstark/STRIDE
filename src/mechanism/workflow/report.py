"""Read-only single-system reports from completed, hash-verified bundles."""

from __future__ import annotations

import base64
import html
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .provenance import runtime_record, sha256


class WorkflowReportError(ValueError):
    """A report input failed integrity or schema checks."""


def _json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise WorkflowReportError(f"expected JSON object: {path}")
    return value


def _checked(root: Path, relative: str, expected: str) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise WorkflowReportError("manifest artifact path must be relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise WorkflowReportError(f"missing or unsafe artifact path: {relative}")
    if sha256(path) != expected:
        raise WorkflowReportError(f"artifact hash mismatch: {relative}")
    return path


def _columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    if not required.issubset(frame.columns) or frame.empty:
        raise WorkflowReportError(f"{name} is empty or missing columns: {sorted(required)}")


def build_report(dataset_dir: str | Path, run_effects_dir: str | Path, output_dir: str | Path) -> Path:
    """Render stored values only; original trajectories and configs are not required."""

    dataset = Path(dataset_dir).expanduser().resolve()
    effects = Path(run_effects_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists() or any(destination.is_relative_to(root) or root.is_relative_to(destination)
                                   for root in (dataset, effects)):
        raise WorkflowReportError("report output must be a new directory outside the input bundles")
    summary_path = dataset / "replicate_aggregation_manifest.json"
    export_path = dataset / "downstream_export_manifest.json"
    summary, export = _json(summary_path), _json(export_path)
    if summary.get("purpose") != "trajectory_to_replicate_aware_stride_dataset":
        raise WorkflowReportError("unsupported dataset manifest purpose")
    execution_path = _checked(effects, "workflow_execution.json", summary["workflow_execution_sha256"])
    execution = _json(execution_path)
    if export["workflow_execution_sha256"] != sha256(execution_path):
        raise WorkflowReportError("export and summary refer to different executions")
    provenance_path = _checked(effects, "workflow_provenance.json", execution["workflow_provenance_sha256"])
    provenance = _json(provenance_path)
    if execution["workflow_config_sha256"] != summary["workflow_config_sha256"]:
        raise WorkflowReportError("summary and execution configurations differ")
    profile_path = _checked(dataset, summary["profile_path"], summary["profile_sha256"])
    profile = pd.read_csv(profile_path)
    _columns(profile, {"canon_label", "scale_index", "scale_level", "region_id", "rho", "coherence", "gated", "status"}, "profile")
    if profile.duplicated(["canon_label", "scale_index"]).any():
        raise WorkflowReportError("duplicate profile identity")
    if not np.isfinite(profile[["rho", "coherence"]].to_numpy(float)).all():
        raise WorkflowReportError("profile rho and coherence must be finite")
    items = profile[profile.scale_level.eq("residue")].copy()
    if items.empty or items.canon_label.duplicated().any() or not np.isfinite(items.rho).all():
        raise WorkflowReportError("item profile must contain unique finite rho values")
    if not items.rho.between(0, 1).all():
        raise WorkflowReportError("rho must lie in [0, 1]")
    labels = items.canon_label.str.rsplit(":", n=1, expand=True)
    if labels.shape[1] != 2:
        raise WorkflowReportError("item keys must have chain:coordinate form")
    items["chain"] = labels[0]
    items["coordinate"] = pd.to_numeric(labels[1], errors="raise")
    records = execution["runs"]
    exports = {record["run_id"]: record for record in export["outputs"]}
    run_ids = [record["id"] for record in records]
    if len(set(run_ids)) != len(run_ids) or len(run_ids) < 2 or set(exports) != set(run_ids) or len(exports) != len(export["outputs"]):
        raise WorkflowReportError("missing or duplicate run records")
    run_data = []
    for record in records:
        rid = record["id"]
        _checked(effects, record["effects_path"], record["effects_sha256"])
        volume_path = _checked(effects, record["volume_path"], record["volume_sha256"])
        volume = pd.read_csv(volume_path, sep="\t", header=None)
        if volume.shape != (record["frame_count"], 2) or not np.isfinite(volume.to_numpy(float)).all():
            raise WorkflowReportError(f"invalid volume table for {rid}")
        exported = exports[rid]
        if exported["source_sha256"] != record["effects_sha256"]:
            raise WorkflowReportError(f"export source differs from execution: {rid}")
        path = _checked(dataset, exported["output_path"], exported["output_sha256"])
        frame = pd.read_csv(path)
        _columns(frame, {"label", "r"}, "exported effects")
        if frame.label.duplicated().any() or set(frame.label) != set(items.canon_label) or not np.isfinite(frame.r).all():
            raise WorkflowReportError(f"inconsistent item identities or nonfinite effects for {rid}")
        run_data.append((rid, volume.iloc[:, 1].to_numpy(float), frame.set_index("label").r))
    groups = profile[profile.scale_level.eq("domain")]
    if groups.empty:
        raise WorkflowReportError("report requires configured-group rows")
    if groups.canon_label.duplicated().any() or set(groups.canon_label) != set(items.canon_label):
        raise WorkflowReportError("configured groups must contain each observed item exactly once")
    if groups.groupby("region_id")[["rho", "coherence"]].nunique(dropna=False).gt(1).any().any():
        raise WorkflowReportError("inconsistent values for a repeated support")
    groups = groups.groupby("region_id", sort=True).agg(
        support_size=("canon_label", "nunique"), rho=("rho", "first"), coherence=("coherence", "first")
    ).reset_index()
    if groups.support_size.sum() != len(items):
        raise WorkflowReportError("configured groups do not partition the item profile")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        figures = []
        with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False}):
            def save(fig, name):
                path = staging / name
                fig.savefig(path, dpi=160, facecolor="white")
                plt.close(fig)
                figures.append(name)

            prep = provenance["workflow"]["preprocessing"]
            interval_ns = prep["frame_interval_ps"] * prep["frame_stride"] / 1000
            fig, axes = plt.subplots(len(run_data), 1, figsize=(10, 2*len(run_data)), sharex=True, sharey=True, layout="constrained")
            for ax, (rid, volume, _) in zip(np.atleast_1d(axes), run_data):
                ax.plot(np.arange(len(volume))*interval_ns, volume, lw=.8)
                ax.set(title=str(rid), ylabel=r"Volume ($\AA^3$)")
            np.atleast_1d(axes)[-1].set_xlabel("Time from first sampled frame (ns; declared spacing)")
            save(fig, "01_volume.png")
            chains = sorted(items.chain.unique())
            fig, axes = plt.subplots(1, len(chains), figsize=(10, 3.5), squeeze=False, layout="constrained")
            for ax, chain in zip(axes[0], chains):
                data = items[items.chain.eq(chain)].sort_values("coordinate")
                ax.scatter(data.coordinate, data.rho, s=12)
                ax.set(title=str(chain), xlabel="Coordinate", ylabel="Item magnitude rho", ylim=(0, 1))
            save(fig, "02_item_rho.png")
            # Descriptive ordering only; no rank or significance is inferred.
            top = items.sort_values(["rho", "canon_label"], ascending=[False, True]).head(12)
            fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
            offsets = np.linspace(-.25, .25, len(run_data))
            for offset, (rid, _, values) in zip(offsets, run_data):
                ax.scatter(values.loc[top.canon_label], np.arange(len(top))+offset, label=str(rid), s=25)
            ax.axvline(0, color="#777777", lw=.8)
            ax.set_yticks(np.arange(len(top)), top.canon_label)
            ax.set_xlabel("Signed correlation r; up to 12 highest item magnitude-rho rows")
            ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=min(3, len(run_data)))
            save(fig, "03_signed_correlations.png")
            fig, axes = plt.subplots(1, 2, figsize=(11, max(4, len(groups)*.4)), sharey=True, layout="constrained")
            names = [f'{row.region_id.split("/")[-2]}/{row.region_id.split("/")[-1]} (n={row.support_size})' for row in groups.itertuples()]
            for ax, column, label in zip(axes, ("rho", "coherence"), ("Magnitude rho", "Profile coherence")):
                ax.scatter(groups[column], np.arange(len(groups)), s=30)
                ax.set_yticks(np.arange(len(groups)), names)
                ax.set(xlabel=label, xlim=(0, 1.03))
            save(fig, "04_groups.png")
        titles = ("Pocket-volume traces", "Residue-level magnitude stability", "Signed correlations across runs", "Group magnitude stability and profile coherence")
        images = "".join(f'<h2>{title}</h2><img alt="{title}" src="data:image/png;base64,{base64.b64encode((staging/name).read_bytes()).decode()}">' for title, name in zip(titles, figures))
        title = html.escape(str(summary["dataset_id"]))
        page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} STRIDE report</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:30px auto;padding:0 20px;color:#242424}}img{{width:100%;height:auto}}td,th{{padding:6px;text-align:left;border-bottom:1px solid #ddd}}table{{border-collapse:collapse}}h1{{font-size:28px}}h2{{font-size:20px}}</style>
<h1>{title}: one system across repeated runs</h1><p>{len(items)} observed residue keys; {len(run_data)} run labels. Stored values are shown without refitting. The input manifests and used artifact hashes were checked; this is not an independent trajectory audit.</p>
<p>Rho is support-specific magnitude stability. It does not establish sign agreement or causal effects. Profile coherence measures within-run sign homogeneity averaged across runs; pooled signed-fit eligibility is separate. The highest-rho examples are selected after inspection.</p>
<p>Thresholds are provisional. K=3 fits are weakly identified; support uncertainty uses a zero-covariance approximation. Larger supports define different aggregate objects. Conditional signed outputs do not establish post-selection coverage or FDR control.</p>
<p>Stored status counts: {html.escape(str(profile.status.value_counts().to_dict()))}. This report does not establish cross-system homology or recurrence.</p>{images}
<h2>Configured support values</h2>{groups.to_html(index=False, float_format=lambda v:f"{v:.6f}")}</html>'''
        (staging / "report.html").write_text(page)
        groups.to_csv(staging / "report_groups.csv", index=False)
        item_values = items[["canon_label", "chain", "coordinate", "rho", "status"]].copy()
        for rid, _, values in run_data:
            item_values[f"r_{rid}"] = item_values.canon_label.map(values)
        item_values.to_csv(staging / "report_items.csv", index=False)
        manifest = {
            "purpose": "single_system_presentation_only", "stage_provenance": {"stage": "report", "runtime": runtime_record()},
            "scientific_values_recalculated": False,
            "input_manifests": {"summary": sha256(summary_path), "export": sha256(export_path), "execution": sha256(execution_path)},
            "artifacts": {p.name: sha256(p) for p in sorted(staging.iterdir())},
        }
        (staging / "report_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
        staging.rename(destination)
        return destination / "report.html"
    except Exception:
        plt.close("all")
        shutil.rmtree(staging, ignore_errors=True)
        raise
