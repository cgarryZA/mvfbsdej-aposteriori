# A posteriori error estimates for fully coupled McKean–Vlasov FBSDEs with jumps

[![arXiv](https://img.shields.io/badge/arXiv-2611.17087-b31b1b.svg)](https://arxiv.org/abs/2611.17087)
[![DOI](https://zenodo.org/badge/github/1455784175.svg)](https://doi.org/10.5281/zenodo.25020625)

**Chunrong Feng and Christian Garry** · Department of Mathematical Sciences, Durham University

---

## Reproducing the paper's numerical results

Run from the repository root. This needs Bash and `uv` (Git Bash on Windows); the first run creates `.venv/` and installs the dependencies.

```bash
./run.sh --rescore   # Score the saved checkpoints again and reuse the closed-form results; replaces rerun/
./run.sh --compare   # Report how rerun/results/ differs from results/ (writes nothing)
```

`--compare` exits with status 1 on a structural mismatch, such as a missing file or a changed key, list length or non-numeric value. Numerical differences do not change the exit status: a value changed from 1 to 1,000,001 still gives zero structural mismatches, so inspect the reported differences. For cohort files, the first count is the number of matching `(budget, training seed)` keys.

Retraining also replaces `rerun/` when it succeeds, so run `--compare` straight after whichever mode you want to inspect:

```bash
./run.sh --retrain   # Rerun the paper's studies and fit new checkpoints; replaces rerun/
./run.sh --compare
```

`./run.sh` alone sets up the environment and lists the modes.

See the [reproduction guide](REPRODUCING.md) for setup, running the studies and [redrawing the figures](REPRODUCING.md#redrawing-the-figures).

## Repository structure

| Path | Contents |
| --- | --- |
| `run.sh` | Reproduction script |
| `mvfbsdej/` | Models and numerical methods |
| `experiments/` | The settings and outputs of the paper’s numerical studies |
| `plotting/` | The code that draws the paper’s figures from `results/` |
| `results/` | Saved numerical results and model checkpoints |
| `tests/` | Numerical and reproduction tests |
| `deps/` | Bundled estimator wheel and installer |

## From the paper to the code

Each row maps a result in the paper to the code under `experiments/` that produces it and the data saved under `results/`. The studies run in the order of `STUDIES` in [`experiments/runner.py`](experiments/runner.py).

| In the paper | Study module | Saved results |
| --- | --- | --- |
| Discrete two-sided equivalence on the linear benchmark (figure), with its seed, monotonicity, pure-jump and particle-law sweeps | [`linear/discrete.py`](experiments/linear/discrete.py) | `linear/discrete/*.json` |
| Monotonicity constants of the linear and full-law benchmarks | [`linear/monotonicity.py`](experiments/linear/monotonicity.py) | `linear/monotonicity.json` |
| Effectivity for range and kernel perturbations in the rectangular cases (table) | [`vector.py`](experiments/vector.py) | `linear/vector.json` |
| Full-tuple-law benchmark: per-component effectivity (table) | [`fulllaw.py`](experiments/fulllaw.py) | `linear/fulllaw.json` |
| Sine-terminal benchmark with a nonzero orthogonal martingale | [`sine.py`](experiments/sine.py) | `sine/mnonzero.json` |
| Continuous-mark, infinite-activity and NIG mark benchmarks | [`marks/continuous.py`](experiments/marks/continuous.py), [`marks/cutoff.py`](experiments/marks/cutoff.py), [`marks/nig.py`](experiments/marks/nig.py) | `marks/continuous.json`, `marks/cutoff.json`, `marks/nig.json` |
| Integrand effectivity on the continuous-mark benchmark (figure) | [`marks/matched_channels.py`](experiments/marks/matched_channels.py) | [`marks/matched_channels.json`](results/marks/matched_channels.json) (baseline), [`marks/matched_beta03.json`](results/marks/matched_beta03.json) and [`marks/matched_beta2.json`](results/marks/matched_beta2.json) (other feedback strengths) |
| Continuous-time estimate on the coarse grids (figure), its exact population rows and the refinement of its reference | [`linear/continuous/`](experiments/linear/continuous/) | [`main.json`](results/linear/continuous/main.json) (simulated comparison), [`exact.json`](results/linear/continuous/exact.json) (exact population rows), [`refinement.json`](results/linear/continuous/refinement.json) (paired refinement); the other reference resolutions are in [`linear/continuous/`](results/linear/continuous/) |
| Neural solver on the linear benchmark: estimator and error against training budget | [`split_sample_cohorts.py`](experiments/split_sample_cohorts.py), cohort `validation` (the benchmark identifier saved in these files) | [`linear/neural/scores.json`](results/linear/neural/scores.json) |
| Picard/LSMC estimator and error versus iteration (figure) | [`split_sample_cohorts.py`](experiments/split_sample_cohorts.py), cohort `lsmc` | `linear/lsmc/` |
| Mean-field inventory benchmark (figure) | [`split_sample_cohorts.py`](experiments/split_sample_cohorts.py), cohort `lqinventory` | `lqinventory/scores.json` |
| Paired nonlinear-mean jump study (figure) | [`nonlinear_mean.py`](experiments/nonlinear_mean.py) | `nonlinear_mean/` |
| State-nonlinear benchmark (figure) and its numerical reference | [`state_nonlinear/`](experiments/state_nonlinear/) | [`state_nonlinear/study.json`](results/state_nonlinear/study.json) and [`scores.json`](results/state_nonlinear/scores.json) (figure); reference tables in [`state_nonlinear/reference/`](results/state_nonlinear/reference/) |
| Inventory control on the particle system (figure) | [`lqinventory/control.py`](experiments/lqinventory/control.py) | `lqinventory/control.json`, `lqinventory/ensembles.npz` |
| Change in effectivity under the candidate's own statistics (table) | [`solver_comparisons/candidate_stats_effectivity.py`](experiments/solver_comparisons/candidate_stats_effectivity.py) | `solver_comparisons/candidate_stats_effectivity.json` |
| Checkpoint selection on independent data (table) | [`solver_comparisons/checkpoint_selection.py`](experiments/solver_comparisons/checkpoint_selection.py) | `solver_comparisons/checkpoint_selection.json` |
| Held-out training objective: one held-out loss per neural checkpoint | [`solver_comparisons/heldout_objective.py`](experiments/solver_comparisons/heldout_objective.py) | `solver_comparisons/heldout_objective.json` |

A cohort directory holds the checkpoints (`ckpt/`), their index (`checkpoints.json`) and the scores (`scores.json`). The identifier saved inside a file can differ from its directory name; the one that matters is `validation` for `linear/neural/`, given in the table.

## Citation

Version 0.1.0 of the code, results and checkpoints is archived on [Zenodo](https://doi.org/10.5281/zenodo.25020626). For the paper citation, see GitHub’s **Cite this repository** menu or [`CITATION.cff`](CITATION.cff).

## Licensing

The code uses the MIT licence. The saved results and checkpoints use CC BY 4.0. The bundled estimator wheel carries its own MIT licence. [MIT licence](LICENSE) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
