"""Checkpoint selection by the plug-in estimator and by the held-out training loss, judged on an independent test cohort.

For each study and training seed, every saved checkpoint is scored on one common selection batch S: the plug-in
estimator under its frozen pilot statistics from batch A and, for the two neural studies, the held-out consistency
loss. Its full discrete error is measured on an independent common test cohort T. No checkpoint is retrained.

``score`` writes solver_comparisons/checkpoint_selection.json.
"""
import os
import time

import numpy as np
import torch

from mvfbsdej.methods.neural import on_device

from ..common import results_io, cohort_runs
from ..common.rowchecks import cell_key, cell_rows, check_checkpoint_ids, check_squared, cohort_grid
from ..common.seeds import HELDOUT_SEED, candidate_chunk_seed, selection_seed, check_distinct, pilot_seed, score_seed
from ..common.seeds import selection_test_seed as cohort_seed
from .candidate_stats_effectivity import PAPER as CANDSTATS
from ..common.cohorts import COHORTS, PILOT_PATHS, make_adapter

RESULT = "solver_comparisons/checkpoint_selection.json"

PAPER = {"studies": ["validation", "lsmc", "lqinventory"], "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
         "B_A": PILOT_PATHS, "B_S": 100_000, "B_T": 800_000, "T_CHUNK": 100_000}


class DAccumulator:
    """Float64 per-node sums of squared tuple errors, so D_pi over several chunks equals D_pi on their union."""

    def __init__(self, N):
        self.N, self.n = N, 0
        self.sx, self.sy = np.zeros(N + 1), np.zeros(N + 1)
        self.sz, self.su = np.zeros(N), np.zeros(N)

    def add(self, cand, exact):
        N = self.N
        self.sx += (np.subtract(cand.Xh, exact["X"], dtype=np.float64) ** 2).sum(axis=0)
        self.sy += (np.subtract(cand.Yh, exact["Y"], dtype=np.float64) ** 2).sum(axis=0)
        self.sz += (np.subtract(cand.Zh[:, :N], exact["Z"], dtype=np.float64) ** 2).sum(axis=0)
        self.su += (np.subtract(cand.Uh[:, :N], exact["U"], dtype=np.float64) ** 2).sum(axis=0)
        self.n += cand.Xh.shape[0]

    def value(self, tau, nu):
        n = self.n
        return float(np.max(self.sx / n) + np.max(self.sy / n)
                     + np.sum(tau * self.sz / n) + np.sum(tau * nu * self.su / n))


def jump_weight(p):
    """Single-mark intensity weight of the U-term: nu1 in the linear benchmark, nu in inventory."""
    return float(p["nu1"] if "nu1" in p else p["nu"])


def check_streams(seeds, n_chunks):
    """A, S and every T chunk are pairwise disjoint and avoid the held-out batch and the scoring and
    candidate-statistics streams of the scored cohorts. A is the production pilot batch of the training seed."""
    scored = sorted({s for c in COHORTS.values() for s in c["seeds"]})
    labelled = [("held-out batch", HELDOUT_SEED)]
    labelled += [(f"scoring batch B of training seed {s}", score_seed(s)) for s in scored]
    labelled += [(f"chunk {k} of candidate batch C of training seed {s}", candidate_chunk_seed(s, k)) for s in scored
                 for k in range(cohort_runs.chunk_count(CANDSTATS, "B_C", "C_CHUNK"))]
    labelled += [(f"{name} of training seed {s}", seed_of(s)) for s in seeds
                 for name, seed_of in (("pilot batch A", pilot_seed), ("selection batch S", selection_seed))]
    labelled += [(f"chunk {k} of test cohort T of training seed {s}", cohort_seed(s, k)) for s in seeds
                 for k in range(n_chunks)]
    check_distinct(labelled, "checkpoint_selection")


def _config(settings):
    return dict(studies=list(settings["studies"]), seeds=list(settings["seeds"]),
                **{k: settings[k] for k in ("B_A", "B_S", "B_T", "T_CHUNK")})


def score(settings, results_dir, checkpoints_dir, device):
    """Evaluate every saved checkpoint of the training seeds settings["seeds"] in the cohorts of settings["studies"]
    recorded under checkpoints_dir, on each cohort's recorded budgets, and write
    <results_dir>/solver_comparisons/checkpoint_selection.json."""
    seeds = list(settings["seeds"])
    B_A, B_S, T_CHUNK = (settings[k] for k in ("B_A", "B_S", "T_CHUNK"))
    n_chunks = cohort_runs.chunk_count(settings, "B_T", "T_CHUNK")
    check_streams(seeds, n_chunks)
    packs, cohorts = [], {}
    for study in settings["studies"]:
        adapter = make_adapter(study)
        index = cohort_runs.open_cohort(adapter, checkpoints_dir)
        missing = sorted(set(seeds) - set(index["_config"]["seeds"]))
        if missing:
            raise ValueError(f"{study}: training seeds {missing} are not in the checkpoint index")
        packs.append((study, adapter))
        cohorts[study] = index["_config"]["budgets"]
    fp = cohort_runs.fingerprint(device)
    rows, worst_check, t0 = [], 0.0, time.perf_counter()
    for study, adapter in packs:
        nu, tau, N = jump_weight(adapter.p), adapter.tau, adapter.N
        with torch.no_grad():
            for seed in seeds:
                # One seed's checkpoints share its pilot, selection and test batches; each keeps its own statistics,
                # scores and accumulator.
                budgets = cohorts[study]
                nets, stats = cohort_runs.load_seed(adapter, checkpoints_dir, device, seed, budgets, B_A)
                md_S = adapter.make_model_batch(selection_seed(seed), B_S)
                E_S, L_S = [], []
                x_S = None if adapter.training_loss is None else on_device(md_S, device)
                for net, st in zip(nets, stats):
                    cand_S = adapter.evaluation.rollout(net, md_S, st)
                    E_S.append(float(adapter.evaluation.score_E(cand_S, st, md_S)["E_pi"]))
                    L_S.append(None if adapter.training_loss is None else
                               float(adapter.training_loss(net, adapter.p, N, tau, x_S.x0, x_S.dW, x_S.dNc)))
                    del cand_S
                del md_S, x_S
                accs = [DAccumulator(N) for _ in budgets]
                for k in range(n_chunks):
                    md_T, exact = adapter.make_batch(cohort_seed(seed, k), T_CHUNK)
                    for j, (net, st) in enumerate(zip(nets, stats)):
                        cand_T = adapter.evaluation.rollout(net, md_T, st)
                        accs[j].add(cand_T, exact)
                        if k == 0 and j == 0 and seed == seeds[0]:
                            ref = float(adapter.evaluation.true_D(cand_T, exact, md_T))
                            dev = abs(accs[0].value(tau, nu) - ref) / max(abs(ref), 1e-300)
                            if dev > 1e-10:
                                raise RuntimeError(f"{adapter.name} {cell_key(budgets[0], seed)}: streaming D_pi differs "
                                                   f"from true_D by {dev:.2e} on one chunk")
                            worst_check = max(worst_check, dev)
                        del cand_T
                    del md_T, exact
                    if cohort_runs.is_cuda(device):
                        torch.cuda.empty_cache()
                for budget, e, l, acc in zip(budgets, E_S, L_S, accs):
                    rows.append(dict(study=adapter.name, budget=budget, train_seed=seed,
                                     E_plug_S=e, L_S=l, D_T=acc.value(tau, nu)))
                del nets, stats
                print(f"  {adapter.name} seed {seed}: {len(budgets)} checkpoints", flush=True)
    _check_cells(rows, _config(settings), cohorts)
    art = dict(experiment="checkpoint_selection",
               _config=_config(settings),
               streaming_check_max_rel_dev=worst_check,
               fingerprint=fp, scoring_devices=cohort_runs.scoring_devices([adapter for _, adapter in packs], device),
               wall_time_total_s=time.perf_counter() - t0, rows=rows)
    report = summary(rows)
    out = os.path.join(str(results_dir), RESULT)
    results_io.write_json(out, art)
    print(f"wrote {out} ({len(rows)} cells)")
    for name, s in report.items():
        print(name, {c: s[c] for c in ("E", "L") if c in s})
    return out


def _check_cells(rows, config, budgets):
    """Raise ValueError unless rows hold one row per (study, budget, seed) cell, each with a finite nonnegative
    estimator score E_plug_S and test error D_T and, in a study with a held-out loss, a finite nonnegative L_S (None
    in every row of a study without one)."""
    check_checkpoint_ids(rows, "checkpoint_selection")
    want = [(s, b, seed) for s in config["studies"] for b, seed in cohort_grid(config["seeds"], budgets[s], s)]
    cell_rows(rows, lambda r: (r.get("study"), r.get("budget"), r.get("train_seed")), want, "checkpoint_selection")
    for r in rows:
        fields = ("E_plug_S", "D_T") + (("L_S",) if r["L_S"] is not None else ())
        check_squared({k: r[k] for k in fields},
                      f"checkpoint_selection {r['study']} budget {r['budget']} seed {r['train_seed']}")
    for study in config["studies"]:
        losses = {r["L_S"] is None for r in rows if r["study"] == study}
        if len(losses) > 1:
            raise ValueError(f"checkpoint_selection: {study} has a held-out loss L_S in some rows only")


def select(rows, key):
    """Index in rows of the first minimiser of key, so an exact tie goes to the earliest row. summary passes the rows of
    one seed sorted by budget, which makes the tie go to the lowest budget; a caller that needs that must sort them
    the same way."""
    return int(np.argmin([r[key] for r in rows]))


def summary(rows):
    """Per-study test-error ratios R = D_T(checkpoint) / D_T(best saved), per seed and aggregated, for the final
    saved checkpoint and for the checkpoints selected by the estimator (E) and by the held-out loss (L). A checkpoint
    is a hit when its D_T equals the best D_T; the reported E and L budgets are the lowest-budget minimisers of their
    criteria."""
    out = {}
    for name in sorted({r["study"] for r in rows}):
        seeds = []
        for seed in sorted({r["train_seed"] for r in rows if r["study"] == name}):
            cells = sorted((r for r in rows if r["study"] == name and r["train_seed"] == seed),
                           key=lambda r: r["budget"])
            best = select(cells, "D_T")
            if cells[best]["D_T"] == 0:
                raise ValueError(f"checkpoint_selection {name} seed {seed}: the best test error D_T is 0, so the "
                                 f"test-error ratios have no positive denominator")
            rec = dict(train_seed=seed, best_budget=cells[best]["budget"],
                       R_Final=cells[-1]["D_T"] / cells[best]["D_T"],
                       Final_hit=cells[-1]["D_T"] == cells[best]["D_T"])
            for crit, key in (("E", "E_plug_S"), ("L", "L_S")):
                if cells[0][key] is None:
                    continue
                k = select(cells, key)
                rec[f"{crit}_budget"] = cells[k]["budget"]
                rec[f"R_{crit}"] = cells[k]["D_T"] / cells[best]["D_T"]
                rec[f"{crit}_hit"] = cells[k]["D_T"] == cells[best]["D_T"]
            seeds.append(rec)
        agg = dict(Final=dict(worst=float(max(s["R_Final"] for s in seeds)),
                              hits=sum(s["Final_hit"] for s in seeds), seeds=len(seeds)))
        for crit in ("E", "L"):
            R = [s[f"R_{crit}"] for s in seeds if f"R_{crit}" in s]
            if R:
                agg[crit] = dict(median=float(np.median(R)), worst=float(max(R)),
                                 hits=sum(s[f"{crit}_hit"] for s in seeds if f"{crit}_hit" in s),
                                 seeds=len(R))
        out[name] = dict(per_seed=seeds, **agg)
    return out
