# STRIDE

STRIDE connects trajectory preparation, POVME pocket-volume measurement,
residue correlations, uncertainty estimates, repeated-run summaries and an
HTML report. One system with repeated runs can be analyzed on its own.
The statistical core also accepts precomputed scalar effects and marginal
standard errors. STRIDE does not generate molecular dynamics trajectories.

## Install

```bash
git clone https://github.com/daughterofstark/STRIDE.git
cd STRIDE
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For real trajectories, install a compatible POVME launcher and its imported
package in the same Python environment. POVME is an external dependency with
its own license. Supply coordinates prepared for the intended measurement;
STRIDE does not unwrap molecules or repair periodic images.

## From trajectories to a report

Start with matching topology/trajectory files, a reviewed residue map and
group definitions, a declared pocket/reference selection, and frame/uncertainty
settings. The [DENV1 starter](GUIDE.md#denv1-starter) checks one recorded
construct and writes a complete configuration from three input pairs.
It requires no previous correlation files or other serotypes.

Once the configuration exists:

```bash
cfg=DENV1-example/DENV1_stride.yaml
stride validate --config "$cfg"
stride plan --config "$cfg" --output DENV1-example/plan
stride run --config "$cfg" --output DENV1-example/run-effects
stride summarize --config "$cfg" \
  --run-effects DENV1-example/run-effects \
  --output DENV1-example/stride-dataset
stride report --dataset DENV1-example/stride-dataset \
  --run-effects DENV1-example/run-effects --output DENV1-example/report
```

Open `DENV1-example/report/report.html`. The report reads stored values
without refitting. Use new output directories; interrupted runs retain staging
files for checked recovery with `stride resume`. The full contract, example
preparation command and recovery procedure are in [GUIDE.md](GUIDE.md).

## What the summaries mean

The per-residue field is a correlation between pocket volume and distance
from a declared reference. It describes co-variation, not displacement or
causation. Summaries keep the following quantities separate:

- Support-specific magnitude stability, `rho`.
- Profile coherence: weighted sign homogeneity within each run, averaged across runs.
- Fitted between-run and propagated within-run variance components.
- Provisional first-crossing summaries over configured supports.
- Conditional selected-support signed associations.

Magnitude aggregation uses an L2 norm of standardized effects. Its empirical
bias-corrected magnitude term is:

```text
B_R = max(mean(Theta_R)^2 - var(Theta_R, ddof=1) / K, 0)
rho_R = B_R / (B_R + tau_R^2 + sigma2_bar_R)
```

Stored fitted beta is different from B_R. Numerical guards bound rho to
[0, 1]; K<2 gives missing rho. Rho is not a truth probability, a fraction of
biologically reproducible signal, sign agreement, or proof that the same
residue carries an association across runs. Larger supports define different
L2 aggregates, so higher rho across sizes cannot establish stronger evidence.

The frozen dengue application uses provisional, uncalibrated rho 0.5 and
pooled coherence 0.6. The selected support is fitted first; signed outputs are
retained only when its pooled-coherence and finite-mean checks pass.
Downstream Wald/BH summaries use retained finite rows. Their post-selection
coverage/FDR control has not been established. K=3 heterogeneity is weakly
identified and support uncertainty assumes zero within-support covariance.

## Validation and tests

```bash
pytest tests validation/tests -q -rs
```

CI runs core/validation tests on Python 3.10-3.12 and a synthetic
trajectory-to-report/downstream smoke chain. Optional golden and real-POVME
fixtures skip explicitly when absent. The small committed trajectory fixture
uses a POVME-format stub, not a real pocket engine.

V9A characterizes support-size/operator behavior under registered synthetic
assumptions, conditioned on frozen membership aliases. V9B, in the downstream
repository, checks presence-aware recurrence arithmetic. These checks do not
calibrate support selection, establish selected-pipeline inference, or verify
biological homology/mechanism. Expected-value locks are consistency guards.
Accepting other scalar fields does not establish statistical validity for them.

## Repository roles

| Location | Purpose |
|---|---|
| `src/mechanism/` | Statistics, hierarchy and trajectory/report workflow |
| `validation/` | Component validation, V9A and recorded scientific artifacts |
| `tests/` | Core and integration tests |
| `examples/` | Recorded DENV1 starter and synthetic workflow fixture |
| `reference/` | Historical producer used by parity tests |

[STRIDE_downstream](https://github.com/daughterofstark/STRIDE_downstream)
builds S0-S7 report tables.
[figures_paper](https://github.com/daughterofstark/figures_paper) renders the
paper's figures and tables from stored outputs. The single-system HTML report
does not require those two repositories.

Historical names such as `mechanism`, `reproducibility`, `licensed`,
`exploratory`, `significant_fdr`, `serotype` and `conservation` remain for
compatibility. Their names supply no scientific guarantee. See the guide for
the input contracts and provenance limits.

## License

MIT. See [LICENSE](LICENSE). External dependencies/data retain their own licenses.
