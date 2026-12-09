"""The held-out training objective of every checkpoint of each study's cohort, evaluated on one shared batch.

``score`` writes solver_comparisons/heldout_objective.json with one row per checkpoint: its study, budget, training
seed and held-out loss. It requires every held-out loss to be a finite nonnegative real number, since the training
objectives are sums of squared errors.
"""
import os
import time

import torch

from mvfbsdej.methods.neural import on_device
from ..common import cohort_runs, results_io
from ..common.cohorts import make_adapter
from ..common.rowchecks import check_squared, parse_cell_key
from ..common.seeds import HELDOUT_SEED

RESULT = "solver_comparisons/heldout_objective.json"
# Every checkpoint of every study is evaluated on the one held-out batch HELDOUT_SEED, so the within-seed
# comparisons across checkpoints are paired.
PAPER = {"studies": ["validation", "lqinventory"], "n_paths": 100_000}


def score(settings, results_dir, checkpoints_dir, device):
    """Evaluate the held-out objective of every checkpoint of the cohorts recorded under checkpoints_dir; writes
    <results_dir>/solver_comparisons/heldout_objective.json."""
    n_paths = settings["n_paths"]

    packs = []
    for study in settings["studies"]:
        adapter = make_adapter(study)
        index = cohort_runs.open_cohort(adapter, checkpoints_dir)
        packs.append((adapter, index))

    t0 = time.time()
    print("=== held-out solver objective of every checkpoint ===", flush=True)
    rows = []
    for adapter, index in packs:
        md = on_device(adapter.make_model_batch(HELDOUT_SEED, n_paths), device)
        p, N, tau = adapter.p, adapter.N, adapter.tau
        print(f"  {adapter.name}: {len(index['cells'])} cells on one held-out "
              f"batch of {n_paths}", flush=True)
        for budget, seed in sorted(map(parse_cell_key, index["cells"])):
            net = cohort_runs.load_cell(adapter, checkpoints_dir, device,
                                       budget=budget, seed=seed)
            with torch.no_grad():
                L = float(adapter.training_loss(net, p, N, tau, md.x0, md.dW, md.dNc))
            check_squared({"L_heldout": L}, f"{adapter.name} budget {budget} seed {seed}")
            rows.append(dict(study=adapter.name, budget=budget, train_seed=seed, L_heldout=L))

    payload = dict(
        experiment="heldout_objective",
        studies=list(settings["studies"]), n_paths=n_paths, heldout_seed=HELDOUT_SEED, rows=rows,
        elapsed_s=round(time.time() - t0, 1))
    out = os.path.join(str(results_dir), RESULT)
    results_io.write_json(out, payload)
    print(f"wrote {out}", flush=True)
    return out
