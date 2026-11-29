# DENV1: three trajectories to a single-system report

This example prepares one DENV1 system with three runs. It requires compatible
topology/trajectory pairs and a working local POVME installation. It does not
need old correlation CSVs, an EXPORT_v5 directory, or other serotypes.

The new preparation helper uses the complete map and residue-identity record
in `denv1/`. They describe the recorded 236-residue DENV1 construct: 50 NS2B
and 186 NS3 residues. This is a specific worked example, not an automatic
mapping tool for other constructs or proteins. The helper rejects different
residue IDs/names. See `denv1/source.json` for the source archive and hashes.

## Prepare the inputs

Run from the STRIDE checkout after installing its dependencies, for example
with `python -m pip install -e .` in the analysis environment. Keep POVME
installed in that same environment; its launcher must import successfully.
Replace the six example input paths and POVME path below with your own files:

```bash
python examples/dengue_pocket/prepare_denv1_example.py \
  --topology inputs/run_1/protein.gro inputs/run_2/protein.gro inputs/run_3/protein.gro \
  --trajectory inputs/run_1/fitted.xtc inputs/run_2/fitted.xtc inputs/run_3/fitted.xtc \
  --povme-executable tools/POVME2.py \
  --frame-interval-ps 10 \
  --frame-stride 20 \
  --alignment-mode use_supplied_fitted_trajectory \
  --output-dir DENV1-example
```

The path lists are paired in order as run_1, run_2, and run_3. Supply the actual
saved-frame interval. Ten ps and stride 20 reproduce the recorded example's
sampling; they are not universal recommendations. A topology can be reused
only if its atom identities/order are compatible with the corresponding runs.

The recorded runs used already fitted coordinates. The alignment choice is
required: choose `per_frame` only when an additional fit is intended. This
workflow does not unwrap molecules or repair periodic images; supply coordinates
prepared for the declared measurement. Raw GRO numbering is the default here,
preserving negative residue IDs. For compatible PDB numbering, explicitly use
`--residue-numbering parsed`.

Preparation reads each topology and the first trajectory frame, checks the
recorded residue identities/reference selection, and writes:

- `DENV1_stride.yaml`: run paths and declared analysis settings.
- `coordinates.csv`: complete operational residue map.
- `hierarchy.yaml`: a copy of the matching installed hierarchy resource.
- `preparation_manifest.json`: input checks and resource hashes.

It refuses an existing output directory and performs no pocket or effect
analysis. It does not prove atom-order compatibility, convergence, or sampling
adequacy. It does not execute POVME or test that installation's imports.

## Run and read the report

```bash
stride validate --config DENV1-example/DENV1_stride.yaml
stride plan --config DENV1-example/DENV1_stride.yaml --output DENV1-example/plan
stride run --config DENV1-example/DENV1_stride.yaml --output DENV1-example/run-effects
stride summarize --config DENV1-example/DENV1_stride.yaml \
  --run-effects DENV1-example/run-effects --output DENV1-example/stride-dataset
stride report --dataset DENV1-example/stride-dataset \
  --run-effects DENV1-example/run-effects --output DENV1-example/report
```

The report is `DENV1-example/report/report.html`. It shows stored pocket-volume
traces, item magnitude rho, signed correlations across runs, and group rho and
profile coherence. Source CSVs and hash/runtime records accompany the report.
Planning hashes the declared inputs and can take time for large trajectories.
The separate STRIDE_downstream/paper-figure workflow is not needed for this
single-system report. The summary dataset can also be supplied to downstream
reporting when that additional workflow is wanted.

Already completed the recorded analysis? Keep that bundle unchanged. Use the
report command on its existing dataset/run-effects directories with a new
report destination. There is no need to repeat POVME for this example update.

## Scope of the settings

The preset uses the recorded pocket/reference choices, including auto_drift for
the distance reference and a fixed POVME inclusion sphere. They are explicit
compatibility settings, not optimized or calibrated defaults for a new study.
Three runs are this example's design, not a universal sufficiency guarantee.
Magnitude rho, profile coherence, and conditional signed associations remain
different summaries. Rho 0.5 is provisional; support-size, K=3, zero-covariance,
and post-selection inference qualifications still apply.

`prepare_legacy_denv1_pilot.py` remains available for historical reconstruction
from the old project layout. It reads mapping columns from historical results;
it is not the fresh-input starter above. The older `stride.yaml` and incomplete
`coordinates.example.csv` are generic schema examples, not a complete DENV1 run.
