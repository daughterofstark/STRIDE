# STRIDE guide

The [README](README.md) gives the main workflow. This guide holds its input
contracts, example preparation, reproducibility checks and development rules.
Historical milestone documents remain available in Git history; they are not
the current interpretation guide.

## Scientific contract

Inputs to the statistical core are one scalar effect and marginal standard
error per item/run, explicit item identities and support membership. The
trajectory adapter supplies pocket-volume/residue-distance correlations.
It selects C-alpha and otherwise the residue's first atom. The historical
producer has an additional backbone-N fallback, so agreement for the recorded
DENV inputs does not establish equivalence for every atom selection.

Magnitude rho discards sign and carrier identity. Profile coherence is the
mean of within-run `abs(sum z)/sum(abs(z))`. Pooled coherence pools runs/items
before taking the ratio and controls retention of selected signed outputs.
Under the frozen settings, retention requires finite pooled coherence >=0.6
and finite absolute signed mean >1e-12. These are different statistics.

The exact implementation is in
[reproducibility.py](src/mechanism/statistics/reproducibility.py),
[varcomp.py](src/mechanism/statistics/varcomp.py) and
[aggregator.py](src/mechanism/replicate/aggregator.py).
K=3 uses deterministic Bayesian grid fitting with a data-dependent half-normal
heterogeneity prior and the `gate_uncertain` status. Numerical floors do not
calibrate the model. Marginal standard errors cannot recover covariance between
residue estimates sharing volume/reference inputs.

## Hierarchy and coordinate identity

The configured path stores residue, secondary_structure, motif, domain, chain,
protein and complex labels. The frozen DENV configuration disables secondary
structure assignment and leaves motifs empty, so SS/motif/domain are exact
membership aliases. Protein/complex share the root; some group/chain paths
also coincide. Scientific summaries retain each exact membership once.

For overlapping groups, the smallest matching configured set wins; ties use
configuration order. Unmatched residues enter `unassigned`. See
[domain.py](src/mechanism/hierarchy/domain.py) and the installed
[hierarchy YAML](src/mechanism/configs/denv_hierarchy.yaml).
The root configuration copy is retained for CLI compatibility; the packaged
copy is needed when the installation is used away from its checkout.

Group names/ranges are configuration labels, not independently verified
structural findings. Matching coordinate keys is not an alignment or homology
test. Other constructs need reviewed maps and groups.

## Validation and provenance

V9A conditions on registered alias classes and tests support-size behavior
under a K=3 zero-covariance synthetic design. Duplicate production outputs
are checked separately; structural deduplication is not an empirical
invariance rate. Component calibration artifacts apply only to their own
designs. They do not calibrate the frozen hierarchy or selected signed tests.

V9A checks frozen implementation hashes and Git ancestry when history is
available. Shallow/no-Git exports record unavailable history explicitly;
unrelated full histories do not receive verified provenance. Runtime records
are separate from the deterministic scientific manifest. Inspect commands with:

```bash
python -m validation.v9a_frozen_design --help
python -m validation --help
```

The component report renderer can produce Markdown/figure outputs from stored
inputs. Such products are generated evidence for their registered designs,
not maintained documentation or guarantees for arbitrary fields/run designs.

## Development

```bash
python -m pip install -e ".[dev]"
pytest tests validation/tests -q -rs
```

Keep statistics, validation and presentation ownership separate. Do not alter
scientific fixtures to obtain passing tests or rename public fields without
a schema migration. The historical producer in `reference/`, `_legacy.py`
and the capture script are retained because parity/golden tests use them.
Missing external fixtures are explicit skips, never claimed validations.
Report bugs with exact versions, an error message and a small reproduction.

Older source docstrings refer to historical specification/milestone names.
Some legacy field descriptions predate the descriptive interpretation. The
README, current guide and manuscript define their scientific scope. Frozen
implementation hashes are retained; documentation cleanup does not change
estimator or helper source bytes.

Public code and hash checks do not supply missing generation protocols,
coordinate-file archives, independent alignments, joint resampling or
shared-reference sensitivity. Data deposition and permission checks remain
separate release responsibilities. See [LICENSE](LICENSE) for the source license.

## DENV1 starter

The recorded resource covers 236 residues (50 NS2B, 186 NS3). IDs/names and the
reference selection must match that construct; other constructs need reviewed
resources. Source hashes are in `examples/dengue_pocket/denv1/source.json`.
Replace the input paths and POVME launcher with real files:

```bash
python examples/dengue_pocket/prepare_denv1_example.py \
  --topology inputs/run_1/protein.gro inputs/run_2/protein.gro inputs/run_3/protein.gro \
  --trajectory inputs/run_1/fitted.xtc inputs/run_2/fitted.xtc inputs/run_3/fitted.xtc \
  --povme-executable tools/POVME2.py \
  --frame-interval-ps 10 --frame-stride 20 \
  --alignment-mode use_supplied_fitted_trajectory --output-dir DENV1-example
```

Lists are paired by run order. Declare the actual saved-frame spacing. The
example's spacing/stride are compatibility settings, not sampling advice.
The helper reads topologies and first frames, checks identities and writes
the YAML, full map, hierarchy copy and preparation manifest. It does not run
POVME, establish full atom-order compatibility, or assess convergence. It
refuses an existing destination. Continue with the README's workflow commands.

## Trajectory configuration

The contract is in [workflow/schema.py](src/mechanism/workflow/schema.py).
The generic [example YAML](examples/dengue_pocket/stride.yaml) and
`coordinates.example.csv` illustrate the format; the latter is incomplete.
Each run declares one `trajectory` or an ordered `trajectories` list, never
both, plus a matching topology. Selected protein residue IDs must be globally
unique, including across chains.

| Choice | Meaning |
|---|---|
| `preprocessing.residue_numbering` | Default `parsed`; `raw_gro` preserves raw five-column GRO IDs across negative-to-zero parser rollover. It does not resolve ID collisions. |
| `preprocessing.alignment_mode` | Default `per_frame`; `use_supplied_fitted_trajectory` uses coordinates without a second alignment. It does not unwrap molecules. |
| `preprocessing.alignment_reference` | `topology` or `trajectory_first_frame`. |
| `pocket.reference.center_mode` | `atom_group_com` or `mean_residue_com`. |
| `pocket.reference.time_mode` | Default `fixed`; `dynamic` follows the centre for distance traces; `auto_drift` uses dynamic only above the declared maximum-drift bound. |
| Pocket settings | Explicit radius, grid spacing, cutoff, convex-hull choice and processor count. |
| `uncertainty` | Paired block method, draw count, confidence level and seed. |
| `aggregation` | Provisional rho reference, interval alpha and coherence setting. |

POVME points stay fixed from the first prepared frame even when the distance
reference moves. The launcher runs under STRIDE's Python interpreter. Verify
that its imported `povme` package works in that environment. Mapping and group
configuration are needed for combined summaries and downstream export.

## Outputs, interruption and handoff

`stride run` writes prepared coordinates, POVME input/points/logs, volumes,
per-run `item_effects.csv` and provenance/execution manifests. Plans hash the
declared input files, which can take time for large trajectories. Summary and
export check matching configuration, run identity and stored effect/volume
hashes. New destinations prevent partial runs being mistaken for completed work.

Keep `.run-effects.tmp-*` if a run is interrupted. With the same YAML and an
unused final output path:

```bash
stride resume --config path/to/stride.yaml \
  --staging path/to/.run-effects.tmp-ID --output run-effects
```

Resume verifies source/configuration hashes, reuses complete runs and rebuilds
incomplete runs. Interrupted material is retained under `interrupted_runs/`.
Use a persistent session such as tmux; do not assemble completed bundles by
copying partial files manually. Stage manifests retain their own runtime/code
records; new commands do not rewrite completed historical manifests.

`stride report` reads stored values, validates used hashes and writes HTML,
four PNGs, source CSVs and its runtime/hash manifest. Original trajectory paths
need not remain available. It requires compatible residue/group profiles and
`chain:coordinate` item keys. This is not an independent trajectory audit.

For a run-only handoff to the installed companion downstream package:

```bash
stride export-downstream --config path/to/stride.yaml \
  --run-effects run-effects --output downstream-input
python -m stride_analysis --data-root downstream-input \
  --output-dir canonical-output --no-require-summaries
```

Use `stride summarize` for a dataset containing both run observations and
combined profiles. No cross-system alignment is inferred by either command.
`prepare_legacy_denv1_pilot.py` remains for DENV1-DENV4 historical reconstruction:
it recovers mapping columns from old CSVs but recomputes effects from declared
coordinates. It is not the fresh-input starter. Other viruses are unsupported
by that helper until their maps/groups are reviewed.

## Fixtures and environment snapshots

The committed fixture uses two synthetic runs and a POVME-format stub:

```bash
stride validate --config examples/synthetic_pocket_fixture/stride.yaml
stride run --config examples/synthetic_pocket_fixture/stride.yaml --output /tmp/stride-effects
stride summarize --config examples/synthetic_pocket_fixture/stride.yaml \
  --run-effects /tmp/stride-effects --output /tmp/stride-dataset
```

Use fresh output paths. This checks interface/provenance behavior, not POVME
science. The opt-in real-POVME test requires a separately licensed immutable
fixture with topology/trajectories, exact configuration/map, executable hash
and version, frame counts and expected effect/volume hashes:

```bash
export STRIDE_REAL_POVME_CONFIG=/archive/fixture/stride.yaml
export STRIDE_REAL_POVME_EXECUTABLE_SHA256=recorded-executable-sha256
export STRIDE_REAL_POVME_EXPECTED_OUTPUTS=/archive/fixture/expected_outputs.json
pytest -m real_povme tests/test_real_povme_integration.py -q
```

The expected JSON has `workflow_config_sha256` and `runs`, keyed by run ID;
each run gives `effects_sha256`, `volume_sha256` and `frame_count`.
An absent fixture skips explicitly. Frozen summaries do not resolve missing
generation provenance or coordinate-redistribution permissions.

```bash
stride archive-environment --povme-source /path/to/POVME_2 --output povme-environment.zip
```

This records current launcher/imported source hashes, package versions and
exclusions. It refuses symlinks, oversized files, credential filenames and
obvious secrets. Review before sharing; the scan is not a guarantee or a
historical environment/OS lock. Record separate toolchain provenance as needed.
