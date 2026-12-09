"""Select the LSMC configuration from saved development runs using the fixed stability and accuracy rule."""
import os

import numpy as np

from ...common import results_io
from .tuning import DEV_SEEDS, config_name, configurations, stable


def load_grid(dev_dir):
    """The record of every configuration of tuning.configurations() under dev_dir, keyed by config name. Each record
    must hold the declared config and nonempty iterates for exactly the development seeds, numbered consecutively
    from 1, and a history that is finite to its end must reach its last scheduled iterate; anything else raises
    ValueError. A history that stops early at an iterate recorded as not finite is accepted as a recorded
    numerical failure."""
    grid = {}
    want_seeds = {str(s) for s in DEV_SEEDS}
    for cfg in configurations():
        name = config_name(cfg)
        path = os.path.join(str(dev_dir), f"{name}.json")
        d = results_io.read_json(path)
        missing = [k for k in ("config", "seeds") if k not in d]
        if missing:
            raise ValueError(f"{path}: development record has no {', '.join(missing)}")
        declared = dict(cfg, continuation=None if cfg["continuation"] is None else list(cfg["continuation"]))
        conflict = sorted(k for k in set(declared) | set(d["config"]) if d["config"].get(k) != declared.get(k))
        if conflict:
            raise ValueError(f"{path}: config {d['config']} differs from the declared {declared} in {conflict}")
        got = set(d["seeds"])
        empty = sorted(s for s in got & want_seeds if not d["seeds"][s])
        if got != want_seeds or empty:
            raise ValueError(f"{path}: development seeds missing {sorted(want_seeds - got)}, unexpected "
                             f"{sorted(got - want_seeds)}, without iterates {empty}")
        scheduled = d["iters"] if cfg["continuation"] is None else cfg["continuation"][0] * cfg["continuation"][1]
        for s, rows in d["seeds"].items():
            if [r["k"] for r in rows] != list(range(1, len(rows) + 1)):
                raise ValueError(f"{path}: seed {s} iterates are not numbered 1 to {len(rows)}")
            if rows[-1]["finite"] and len(rows) != scheduled:
                raise ValueError(f"{path}: seed {s} has {len(rows)} finite iterates of {scheduled} scheduled")
        grid[name] = d
    return grid


def summarise(rec):
    """Solver-internal summary of one configuration across all dev seeds."""
    per = rec["seeds"]
    seeds = [str(s) for s in DEV_SEEDS]
    ok = all(stable(per[s]) for s in seeds)
    last = [per[s][-1] for s in seeds]

    def fin(x):
        return x if isinstance(x, (int, float)) and np.isfinite(x) else float("inf")

    med_inc = float(np.median([fin(r["incY"]) for r in last]))
    med_mse = float(np.median([min(fin(r["mse"]) for r in per[s]) for s in seeds]))
    med_cond = float(np.median([fin(r["cond"]) for r in last]))
    return dict(stable=ok, med_final_incY=med_inc, med_min_holdout_mse=med_mse,
                med_cond=med_cond,
                theta=rec["config"]["theta"], basis=rec["config"]["basis"],
                ridge=rec["config"]["ridge"],
                continuation=rec["config"]["continuation"] is not None)


# Configurations whose median held-out regression error is within this factor of the best are treated as tied, and
# the tie goes to the simplest: the linear basis, then no ridge, then the best-conditioned design. Like the stability
# screen of tuning.stable, this margin decided the frozen configuration.
MSE_TIE = 1.05


def select(dev_dir, out_path):
    """Select the LSMC configuration from the records under dev_dir and write the selection to out_path.

    First keep the stable configurations without continuation and take the largest damping theta among them. At
    that theta, take those whose median held-out error is within MSE_TIE of the best, and choose the simplest of
    them: the linear basis, then the smaller ridge, then the better-conditioned design. Finally compare the stable
    continuation configuration with the smallest median final Picard increment of Y against the winner's: it
    replaces the winner only if its increment is at least as small."""
    grid = {k: summarise(v) for k, v in load_grid(dev_dir).items()}
    plain = {k: v for k, v in grid.items() if not v["continuation"]}
    cont = {k: v for k, v in grid.items() if v["continuation"]}

    surv = {k: v for k, v in plain.items() if v["stable"]}
    if not surv:
        raise ValueError("no stable plain configuration; the selection rule has no candidate")

    thetas = sorted({v["theta"] for v in surv.values()})
    theta = max(thetas)
    at_theta = {k: v for k, v in surv.items() if v["theta"] == theta}

    best_mse = min(v["med_min_holdout_mse"] for v in at_theta.values())
    near = {k: v for k, v in at_theta.items()
            if v["med_min_holdout_mse"] <= best_mse * MSE_TIE}
    winner = sorted(near.items(),
                    key=lambda kv: (kv[1]["basis"] != "LIN", kv[1]["ridge"],
                                    kv[1]["med_cond"], kv[0]))[0]

    cont_stable = {k: v for k, v in cont.items() if v["stable"]}
    cont_note = "no stable continuation configuration"
    if cont_stable:
        best_cont = min(cont_stable.items(), key=lambda kv: kv[1]["med_final_incY"])
        if best_cont[1]["med_final_incY"] <= winner[1]["med_final_incY"]:
            cont_note = f"continuation {best_cont[0]} preferred (at least as stable)"
            winner = best_cont
        else:
            cont_note = (f"continuation {best_cont[0]} stable but shallower "
                         f"({best_cont[1]['med_final_incY']:.2e} vs "
                         f"{winner[1]['med_final_incY']:.2e}); not preferred")

    name, w = winner
    out = dict(selected=name, basis=w["basis"], ridge=w["ridge"], theta=w["theta"],
               continuation=w["continuation"], dev_seeds=DEV_SEEDS,
               med_final_incY=w["med_final_incY"],
               med_min_holdout_mse=w["med_min_holdout_mse"],
               stable_thetas=thetas, n_configs=len(grid))
    out = {k: results_io.finite_or_none(v) if isinstance(v, float) else v
           for k, v in sorted(out.items())}
    results_io.write_json(str(out_path), out, indent=1)
    print(f"configurations evaluated : {len(grid)}")
    print(f"stable plain thetas      : {thetas}")
    print(f"continuation             : {cont_note}")
    print(f"selected                 : {name} "
          f"(basis={w['basis']}, ridge={w['ridge']:g}, theta={w['theta']:g})")
    print(f"wrote {out_path}")
    return out
