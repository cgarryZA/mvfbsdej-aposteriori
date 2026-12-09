"""Estimator under the candidate's own statistics, E_pi(cand; s_own), beside the plug-in estimator for every reported
cell. The relative change of the effectivity D_pi / E_pi between the two is |E_plug / E_cand - 1|: the true error
cancels, so no exact reference is built.

Both are evaluated for the same Batch-B candidate. The candidate's own statistics are estimated on an independent
Batch C, from trajectories propagated with the frozen pilot statistics. Batches A and B are the production pilot and scoring batches of the training seed;
before any path is drawn, every chunk of C is checked to be a stream distinct from A, B and the other chunks.

``score`` writes solver_comparisons/candidate_stats_effectivity.json.
"""
import math
import os
import time

import numpy as np
import torch

from ..common import results_io, cohort_runs
from mvfbsdej.methods import split_sample
from ..common.rowchecks import cell_rows, check_checkpoint_ids, check_squared, parse_cell_key
from ..common.seeds import candidate_chunk_seed as chunk_seed
from ..common.cohorts import PILOT_PATHS, SCORING_PATHS, make_adapter
from .. import nonlinear_mean
from ..common.seeds import check_distinct, pilot_seed, score_seed

RESULT = "solver_comparisons/candidate_stats_effectivity.json"

NONLINEAR = {"nonlinear_mean_0": 0, "nonlinear_mean_1": 1}


def check_streams(seeds, n_chunks):
    """Raise ValueError naming the shared seeds unless the pilot batch A, the scoring batch B and the n_chunks chunks
    of batch C of every training seed in seeds are distinct streams."""
    labelled = [(f"{name} of training seed {s}", seed_of(s)) for s in seeds
                for name, seed_of in (("pilot batch A", pilot_seed), ("scoring batch B", score_seed))]
    labelled += [(f"chunk {k} of batch C of training seed {s}", chunk_seed(s, k))
                 for s in seeds for k in range(n_chunks)]
    check_distinct(labelled, "candidate_stats_effectivity")


PAPER = {"benchmarks": ["validation", "lqinventory", "lsmc", "nonlinear_mean_0", "nonlinear_mean_1"],
         "B_A": PILOT_PATHS, "B_B": SCORING_PATHS, "B_C": 800_000, "C_CHUNK": 100_000}
CHANNELS = ("E_X0", "E_YT", "E_CX", "E_CY")
STAT_COMPONENT = {"mX": "Xh", "mY": "Yh"}


def accumulate(pilot_stats, cand, acc):
    """Fold one Batch-C chunk of cand into the running per-node sums and centred second moments acc: the chunk's
    squared deviations from its own mean are pooled with the earlier chunks' through the difference of the means."""
    chunk_n = None
    for name in pilot_stats.stats:
        comp = STAT_COMPONENT.get(name)
        if comp is None:
            raise KeyError(f"No candidate component is registered for statistic {name!r}.")
        arr = np.asarray(getattr(cand, comp))
        ref = np.asarray(pilot_stats.stats[name], dtype=float)
        if arr.shape[1:] != ref.shape:
            raise ValueError(
                f"Statistic {name!r}: candidate shape {arr.shape[1:]} differs from pilot shape "
                f"{ref.shape}; check STAT_COMPONENT.")
        if not np.isfinite(arr).all():
            bad = int((~np.isfinite(arr)).sum())
            raise ValueError(f"Statistic {name!r}: {bad} non-finite values in batch C.")
        if chunk_n is None:
            chunk_n = arr.shape[0]
        elif arr.shape[0] != chunk_n:
            raise ValueError(
                f"Statistic {name!r}: {arr.shape[0]} paths; expected {chunk_n} in this chunk.")
        s1 = arr.sum(axis=0, dtype=np.float64)
        n_b = arr.shape[0]
        m2_b = np.square(arr - s1 / n_b, dtype=np.float64).sum(axis=0)
        if name in acc["sum"]:
            n_a = acc["n"]
            delta = s1 / n_b - acc["sum"][name] / n_a
            acc["m2"][name] += m2_b + delta ** 2 * (n_a * n_b / (n_a + n_b))
            acc["sum"][name] += s1
        else:
            acc["sum"][name], acc["m2"][name] = s1, m2_b
    acc["n"] += int(chunk_n)


def stats_from_accumulator(pilot_stats, acc):
    """FrozenStats carrying the candidate's mean statistics, their standard errors and the sup Euclidean gap to pilot_stats."""
    n = acc["n"]
    if n < 2:
        raise ValueError(f"own-statistic accumulator holds {n} paths; need at least 2")
    stats, se, gap_per_stat = {}, {}, {}
    node_d2 = None
    for name, s1 in acc["sum"].items():
        m = s1 / n
        var = acc["m2"][name] / (n - 1)
        stats[name] = m
        se[name] = float(np.max(np.sqrt(var / n)))
        diff = np.asarray(pilot_stats.stats[name], dtype=float) - m
        d2 = (diff ** 2).reshape(diff.shape[0], -1).sum(axis=1)
        gap_per_stat[name] = float(np.max(np.sqrt(d2)))
        if node_d2 is not None and len(d2) != len(node_d2):
            raise ValueError(
                f"statistic {name!r} spans {len(d2)} nodes but a previous statistic "
                f"spans {len(node_d2)}")
        node_d2 = d2 if node_d2 is None else node_d2 + d2
    own = split_sample.FrozenStats(stats=stats)
    return own, se, float(np.max(np.sqrt(node_d2))), gap_per_stat


def open_study(bench, checkpoints_dir):
    """(adapter, checkpoint index) of the cohort recorded in the checkpoint index of one study under the results tree
    checkpoints_dir, with every checkpoint file present."""
    adapter = nonlinear_mean.cohort(NONLINEAR[bench]) if bench in NONLINEAR else make_adapter(bench)
    return adapter, cohort_runs.open_cohort(adapter, checkpoints_dir)


def score(settings, results_dir, checkpoints_dir, device):
    """Score every checkpoint of the cohorts of settings["benchmarks"] recorded under checkpoints_dir and write
    <results_dir>/solver_comparisons/candidate_stats_effectivity.json. The effectivity changes of the scored rows are
    evaluated before the file is written, so a row that fails them raises ValueError and leaves any previous file
    untouched."""
    n_chunks = cohort_runs.chunk_count(settings, "B_C", "C_CHUNK")
    benchmarks = list(settings["benchmarks"])
    studies = [open_study(bench, checkpoints_dir) for bench in benchmarks]
    cells = {(adapter.name, *parse_cell_key(key)) for adapter, index in studies for key in index["cells"]}
    check_streams(sorted({seed for _, _, seed in cells}), n_chunks)
    B_A, B_B, B_C, C_CHUNK = (settings[k] for k in ("B_A", "B_B", "B_C", "C_CHUNK"))
    fp = cohort_runs.fingerprint(device)
    rows, t0 = [], time.perf_counter()

    for adapter, index in studies:
        # A cohort with a scoring_device or cpu_threads is scored there, whatever device the run selects.
        dev = getattr(adapter, "scoring_device", device)
        by_seed = {}
        for key in sorted(index["cells"]):
            by_seed.setdefault(parse_cell_key(key)[1], []).append(key)
        scored = {}
        with cohort_runs.host_threads(adapter), torch.no_grad():
            for seed, keys in by_seed.items():
                # One seed's checkpoints share its A, B and C batches; each keeps its own pilot
                # statistics, accumulator, candidate and scores.
                budgets = [parse_cell_key(key)[0] for key in keys]
                nets, pilots = cohort_runs.load_seed(adapter, checkpoints_dir, dev, seed, budgets, B_A)
                if cohort_runs.is_cuda(dev):
                    torch.cuda.empty_cache()
                accs = [{"sum": {}, "m2": {}, "n": 0} for _ in nets]
                for k in range(n_chunks):
                    md_C = adapter.make_model_batch(chunk_seed(seed, k), C_CHUNK)
                    for net, pilot_stats, acc in zip(nets, pilots, accs):
                        cand_C = adapter.evaluation.rollout(net, md_C, pilot_stats)
                        accumulate(pilot_stats, cand_C, acc)
                        del cand_C
                    del md_C
                    if cohort_runs.is_cuda(dev):
                        torch.cuda.empty_cache()
                md_B = adapter.make_model_batch(score_seed(seed), B_B)
                for key, budget, net, pilot_stats, acc in zip(keys, budgets, nets, pilots, accs):
                    own_stats, stats_se, stats_gap, stats_gap_stat = stats_from_accumulator(pilot_stats, acc)
                    cand = adapter.evaluation.rollout(net, md_B, pilot_stats)
                    ch_plug = adapter.evaluation.score_E(cand, pilot_stats, md_B)
                    ch_cand = adapter.evaluation.score_E(cand, own_stats, md_B)
                    Ep, Ec = float(ch_plug["E_pi"]), float(ch_cand["E_pi"])

                    nonfinite = sorted(
                        k for k, v in ({"E_pi_plug": Ep, "E_pi_cand": Ec}
                                       | {f"plug.{c}": float(ch_plug[c]) for c in CHANNELS}
                                       | {f"cand.{c}": float(ch_cand[c]) for c in CHANNELS}).items()
                        if not math.isfinite(v))
                    if nonfinite:
                        raise RuntimeError(
                            f"non-finite scored quantities at {adapter.name} {key}: {nonfinite}")

                    scored[key] = dict(
                        benchmark=adapter.name, budget=budget, train_seed=seed,
                        E_pi_plug=Ep, E_pi_cand=Ec,
                        plug={c: float(ch_plug[c]) for c in CHANNELS},
                        cand={c: float(ch_cand[c]) for c in CHANNELS},
                        stats_se=stats_se, stats_sup_gap=stats_gap,
                        stats_gap_per_stat=stats_gap_stat)
                    del cand
                del md_B, nets, pilots, accs
                if cohort_runs.is_cuda(dev):
                    torch.cuda.empty_cache()
        rows += [scored[key] for key in sorted(index["cells"])]
        print(f"{adapter.name:<12} cells={len(scored):>4}", flush=True)

    art = {"experiment": "candidate_stats_effectivity",
           "benchmarks": benchmarks,
           "B_A": B_A, "B_B": B_B, "B_C": B_C, "C_CHUNK": C_CHUNK,
           "fingerprint": fp, "scoring_devices": cohort_runs.scoring_devices([adapter for adapter, _ in studies], device),
           "wall_time_total_s": time.perf_counter() - t0, "rows": rows}
    _check_cells(rows, cells)
    summarise(art)
    out_path = os.path.join(str(results_dir), RESULT)
    results_io.write_json(out_path, art)
    print(f"wrote {out_path} ({len(rows)} cells)")
    return out_path


def _check_cells(rows, want):
    """Require exactly one row for every cell of want, each with a nonnegative integer budget and train_seed."""
    check_checkpoint_ids(rows, "candidate_stats_effectivity")
    cell_rows(rows, lambda r: (r.get("benchmark"), r.get("budget"), r.get("train_seed")), want,
              f"scored {len(rows)} rows but the experiment specification requires one row for each of "
              f"{len(want)} cells")


def effectivity_change(row):
    """Relative change of the effectivity D_pi / E_pi from the plug-in to the own statistics: |E_plug / E_cand - 1|,
    after requiring both squared scores to be finite and nonnegative and E_cand to be positive."""
    where = f"row {(row.get('benchmark'), row.get('budget'), row.get('train_seed'))}"
    check_squared({k: row.get(k) for k in ("E_pi_plug", "E_pi_cand")}, where)
    if row["E_pi_cand"] <= 0:
        raise ValueError(f"{where}: E_pi_cand={row['E_pi_cand']!r} is not positive")
    return abs(row["E_pi_plug"] / row["E_pi_cand"] - 1.0)


def effectivity_statistics(rows):
    """Per study, the number of rows and the median, 95th percentile (linear interpolation) and maximum of the
    effectivity change over its rows, as fractions: {study: dict(n, median, p95, max)}."""
    per = {}
    for r in rows:
        per.setdefault(r["benchmark"], []).append(effectivity_change(r))
    return {name: dict(n=len(a), median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(np.max(a)))
            for name, a in per.items()}


def summarise(art):
    """Print per study the number of rows and the median, 95th percentile and maximum of the effectivity change in
    percent, then, as a fraction, the median over its rows of the forward residual channel's share of the
    candidate estimator, cand["E_CX"] / E_pi_cand."""
    print(f"\n{'study':<18} {'n':>4} {'median %':>10} {'95th pct %':>11} {'max %':>10} {'med E_CX^cand/E_pi':>19}")
    stats = effectivity_statistics(art["rows"])
    for name in sorted(stats):
        st = stats[name]
        fwd = np.median([r["cand"]["E_CX"] / r["E_pi_cand"] for r in art["rows"] if r["benchmark"] == name])
        print(f"{name:<18} {st['n']:>4} {100 * st['median']:10.4f} {100 * st['p95']:11.4f} "
              f"{100 * st['max']:10.4f} {fwd:19.4f}")
