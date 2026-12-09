# Reproducing the paper’s numerical results

You need Bash and `uv`. On Windows, run every command in this guide in Git Bash. The first run creates `.venv/` with Python 3.12 and installs the dependencies. On Linux x86_64, the default installation uses CPU-only PyTorch.

To rescore the saved checkpoints and see how the fresh scores compare with the saved ones, run this from the repository root:

```bash
./run.sh --rescore
./run.sh --compare
```

**`--rescore` writes `rerun/results/`.** It scores the saved checkpoints on the original samples and copies the saved results of the studies that have no checkpoints: `linear/discrete/`, `linear/continuous/`, `linear/fulllaw.json`, `linear/vector.json`, `linear/monotonicity.json`, `sine/` and `marks/`. Everything else is recomputed from the checkpoints: the `scores.json` of each cohort, `state_nonlinear/study.json` and the results under `solver_comparisons/` and `lqinventory/`. The state-nonlinear reference tables are read from `results/` and not copied.

**`--compare` reads `rerun/results/` against `results/` and leaves both untouched.** It prints one entry per result file. A copied file appears as “the same file byte for byte”, which shows that the copy matched and nothing more. The recomputed files carry the evidence: for a cohort’s `scores.json`, each field reports in how many cells it differs and its largest absolute and relative difference, with the checkpoint and the two values. An illustration (the values are illustrative):

```text
linear/neural/scores.json  [validation: fresh torch 2.6.0+cpu on cpu, saved torch 2.11.0+cu128 on cuda:0]
    90 matching checkpoint IDs
    E_pi_plugin  differs in 90 cells
        largest absolute 6.299e-06 at 0_5 (ckpt/0_5.pt: fresh 2.6435116637718403, saved 2.643517963262257)
        largest relative 2.929e-06 at 3200_4 (ckpt/3200_4.pt: fresh 0.00013700999168215992, saved 0.0001370095903877843)
    D_pi         differs in 90 cells
        largest absolute 5.195e-06 at 0_4 (ckpt/0_4.pt: fresh 1.783349801992067, saved 1.783344607021167)
        largest relative 2.987e-06 at 50_0 (ckpt/50_0.pt: fresh 0.08346614626079422, saved 0.08346639560527294)
```

The other fields follow in the same form. Here the estimator `E_pi_plugin` differs from the saved value in all 90 cells by at most 6.3e-06 in absolute terms and 2.9e-06 in relative terms, which is the size of floating-point differences between the two builds shown in the header. A cell is one checkpoint, identified by its training budget and training seed; `0_5` is budget 0, seed 5.

**Exit status.** `./run.sh --compare` exits 1 if it finds a structural mismatch or if `rerun/results/` contains no results. Otherwise it exits 0. Check the reported numerical differences even when it exits 0. In the example above, “90 matching checkpoint IDs” means that both files contain the same 90 pairs of training budget and seed. The scores and weights can still differ.

The inventory study refines the two checkpoints with the lowest measured regret. A repeat run can select a different checkpoint even with the same settings. If that happens, `--compare` reports the unmatched refinement rows as a structural mismatch.

## Retraining

```bash
./run.sh --retrain
```

`--retrain` reruns every study of the paper and fits new checkpoints: the closed-form and simulation studies are recomputed, the state-nonlinear reference tables are rebuilt, and every cohort is trained from scratch and scored. The least-squares Monte Carlo (LSMC) cohort uses the paper’s frozen configuration; the development sweep that selected it is run only by `--check-lsmc-selection`. Retraining can produce different weights from the same seeds on another device or PyTorch build, so compare its result in the same way. It replaces `rerun/` like `--rescore`: run `./run.sh --compare` on the rescore first, or move `rerun/` aside.

**Memory.** The continuous-refinement study ([`experiments/linear/continuous/refinement.py`](experiments/linear/continuous/refinement.py), saved in [`results/linear/continuous/refinement.json`](results/linear/continuous/refinement.json)) runs only under `--retrain`; `--rescore` copies its saved result. At the paper’s size of 60,000 paths and time resolutions up to 3,840 steps, it holds the driving noise, the fine-grid solution and the candidates retained across the coarse grids. Scaling the traced NumPy allocations of one-seed runs with 250 and 750 paths to 60,000 paths gives about 11.7 GiB for its peak, before interpreter and library overhead. This is an extrapolation; it was not measured at paper size.

To check that the study runs in less memory, run a small version of it. It uses 200 paths and one seed, so it does not reproduce the paper’s numbers. The commands in this guide that call Python use the project interpreter, `.venv/bin/python` on Linux and macOS and `.venv/Scripts/python.exe` on Windows. Set `PY` to it once per shell, from the repository root, with the one line for your platform, and paste the example into a session started with `$PY`.

Linux, macOS:

```bash
PY=.venv/bin/python
```

Windows (Git Bash):

```bash
PY=.venv/Scripts/python.exe
```

```python
from experiments import runner
from experiments.linear.continuous import refinement

study = "linear.continuous.refinement"
small = dict(refinement.PAPER, n_paths=200, n_calibration_paths=200, seeds=[0])
runner.retrain_results("smoke-out", settings={study: small}, studies=[study])
```

## Commands

| Command | What it does |
|---|---|
| `./run.sh` | Sets up the environment and lists the commands. |
| `./run.sh --rescore` | Scores the saved checkpoints on the original samples and copies the saved results of the studies without checkpoints into `rerun/results/`. |
| `./run.sh --retrain` | Reruns the paper’s studies and fits new checkpoints, using the frozen LSMC configuration, into `rerun/results/`. |
| `./run.sh --compare` | Reports how the results in `rerun/results/` differ from the saved ones in `results/`. It leaves both unchanged. |
| `./run.sh --check-lsmc-selection` | Repeats the LSMC tuning sweep on the original development seeds, saves it in `rerun-lsmc-selection/` and prints each setting that differs from the frozen configuration. It exits 0 whether or not any setting differs, so a zero exit does not mean the selection agrees with the frozen configuration. |

**A successful `--rescore` or `--retrain` replaces `rerun/`, so the second of the two overwrites the first. A successful `--check-lsmc-selection` replaces `rerun-lsmc-selection/`.** A failed or interrupted run leaves the previous output in place and keeps what it had written in the directory it prints.

These saved files are inputs of a rescore or belong to a separate run, and `--compare` does not require them in `rerun/results/`:

- Each cohort’s `ckpt/` directory holds the checkpoint weights, one file per cell, and `checkpoints.json` indexes them. Retraining writes both.
- `results/linear/lsmc/blind_epi.json` holds the LSMC estimator values that were saved before the reference errors were evaluated (see “The LSMC blind seal”).
- `results/state_nonlinear/reference/` holds the reference tables. `--rescore` scores against them without copying them; `--retrain` rebuilds them in `rerun/results/`.
- `results/linear/lsmc/tuning/` holds the LSMC tuning sweep, which `--check-lsmc-selection` repeats in `rerun-lsmc-selection/results/`.

## Reading a comparison in detail

To compare any two results directories, give the fresh one first:

```bash
$PY -m experiments.compare FRESH SAVED
```

**Result files.** Except for the inputs listed above, each JSON or NPZ file must be present in both results directories. For JSON, `--compare` checks keys, list lengths and non-numeric values. For NPZ, it checks array names and shapes. It skips run details such as timings and reports known archive differences without counting them as mismatches. The exceptions are listed under `RETIRED_ENTRIES` and `ADDED_ENTRIES` in [`experiments/compare.py`](experiments/compare.py).

**Cohort scores.** For a cohort’s `scores.json`, the benchmark, the batch sizes `B_A` and `B_B`, the time grid `N` and the set of cells must be the same, and each cell must link to the checkpoint of its own budget and seed. Each row must also record the same seeds on both sides. Its `score_seed` selects the scoring batch, and a different seed is a different Monte Carlo sample. Its `pilot_seed` selects the pilot batch, which only some cohorts use: the state-nonlinear cohort has no pilot, so its file has no `B_A` and none of its 30 saved rows has a `pilot_seed`.

For each cell the comparison covers the estimator `E_pi_plugin`, the error `D_pi`, the four channels `E_X0`, `E_YT`, `E_CX`, `E_CY` and, where present, the five error components `D_X`, `D_Y`, `D_Z`, `D_U`, `D_M`. A row that lacks a required field is named and reported, and the other cells are still compared. Two wrong components can still give the right total, so the components are compared as well as `D_pi`. A component that some rows of a file carry and others do not is a structural mismatch. A component that every row of one file carries and no row of the other is reported as “only the fresh scores carry” or “only the saved scores carry” and is not compared.

`i_star` is the time index at which the mean squared backward residual bridge is largest. A row may omit it on both sides. If a row has it, it must be an integer from 0 to `N - 1`, and a row that has it on one side only is a structural mismatch. A valid `i_star` whose value changed is reported as a count of cells and is not a mismatch, since the position of a maximum can move with small numerical differences.

**Reading the differences.** The comparison applies no tolerance and does not identify the cause of a difference. Check the size and location of each reported difference, whatever the exit status. A different device or PyTorch build, which the report prints beside each cohort, can explain small differences.

## The LSMC blind seal

`results/linear/lsmc/blind_epi.json` holds the estimator `E_pi` of every LSMC checkpoint. In the LSMC workflow it is computed and saved before the reference errors of those checkpoints are evaluated. The saved `linear/lsmc/scores.json` reproduces it exactly, and `--retrain` requires its own scores to reproduce its own seal exactly.

`--rescore` recomputes the LSMC scores from the saved checkpoints, possibly on another machine. The scoring requires the same set of (budget, training seed) cells as the seal, with the same batch sizes `B_A` and `B_B`; it does not check the checkpoint contents against the seal. Then:

- If every `E_pi` equals its sealed value, the seal is copied beside the fresh scores.
- If any differs, the rescore still completes. The fresh scores record under `blind_seal_discrepancy` how many cells differ and the largest absolute and relative difference with its checkpoint, the same is printed, and the seal is not copied.

## The LSMC tuning records

`results/linear/lsmc/tuning/` holds the development sweep from which the frozen LSMC configuration was selected, and its `selected_config.json` is that selection. `--rescore` and `--retrain` use the frozen settings in `experiments/linear/cohorts.py` and do not read these files. `--check-lsmc-selection` repeats the sweep on the development seeds, writes its own trial records to `rerun-lsmc-selection/results/linear/lsmc/tuning/` and selects the configuration from them.

## The candidate-statistics result

`results/solver_comparisons/candidate_stats_effectivity.json` combines two runs, and its fingerprints record both:

- The linear neural and inventory cohorts were scored on the GPU (`cuda:0`, torch 2.11.0+cu128). The LSMC cohort was requested on the GPU in the same job, but its LSMC calculation runs on the host (see “LSMC execution and precision”).
- The two nonlinear-mean cohorts were scored separately on the CPU with one thread, as they were trained. Their `cohort_fingerprints` entry records this run.

A fresh `--rescore` scores all five cohorts in one run and writes one `fingerprint` and a `scoring_devices` entry in place of `cohort_fingerprints`; `scoring_devices` gives each cohort’s device: the requested device for the linear neural and inventory cohorts, and the CPU for the LSMC and nonlinear-mean cohorts.

To print the median, 95th percentile and maximum effectivity change per study from the saved rows, run this from the repository root:

```bash
$PY -c "from experiments.common import results_io; from experiments.solver_comparisons import candidate_stats_effectivity as c; c.summarise(results_io.read_json('results/' + c.RESULT))"
```

## PyTorch builds

To switch to a CUDA build, run `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 ./run.sh`. This installs the torch version pinned in `requirements.txt` from the specified index. To choose a different requirements file, set `REQUIREMENTS`. After updating dependencies or the bundled wheel, run `./run.sh` alone to refresh the environment. To recreate the environment exactly, delete `.venv/` first.

The default environment pins torch 2.6.0. The saved cohort files record the build that scored them under `fingerprint`:

| Saved results | Build recorded |
|---|---|
| Linear neural, LSMC and state-nonlinear cohorts | torch 2.11.0+cu128 |
| Inventory cohort | torch 2.6.0+cu124 |
| Nonlinear-mean cohorts | torch 2.6.0+cpu |

A rescore in the default environment is therefore a comparison across builds for the linear neural, LSMC and state-nonlinear cohorts; `--compare` quantifies the differences. The inventory file also records `disable_cublaslt: "1"`: the published inventory run set `DISABLE_CUBLASLT=1`, which `run.sh` does not set.

## LSMC execution and precision

The LSMC cohort fits its regressions on the host in float64, and the checkpoints store the fitted coefficients as float64. Its rollout is a float64 NumPy calculation on the host, whatever device the scoring job requests, and the candidate paths are cast to float32 before they are scored. The `fingerprint` of the saved `linear/lsmc/scores.json` records the requested device (`cuda:0`) and float32.

## Redrawing the figures

[Set `PY` for your platform](#retraining), then run the following from the repository root.

```bash
$PY -m pip install matplotlib==3.10.5 pyparsing==3.2.5
$PY -m plotting --out DIR
```

This redraws the figures from `results/` into `DIR`. Use `--results` to read a different results directory.

## Tests

Run `$PY -m pytest`. The suite takes about a minute; `-m "not slow"` skips the few tests that build a numerical reference or run a full scoring pipeline.
