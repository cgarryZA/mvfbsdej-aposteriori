"""Interacting-particle control evaluation of the inventory checkpoints: estimator, tuple error and regret on one model.

The study trains nothing: score evaluates the saved inventory checkpoints.

Each saved inventory network is run as the closed-loop feedback u = -Y/R of the p-particle
system with empirical-mean coupling. Its estimator E_{pi,p}, its error D_{pi,p} against the
particle Euler-FBSDE solution and its regret against the discrete optimum all come from the
same trajectories; see mvfbsdej.lqinventory.control. A development pilot over
p = 1e3, 1e4, 1e5 on the late checkpoints fixed the sizes below.

Design, fixed before any test-cohort result:
  * cohorts A and B are disjoint sets of independent ensembles, common to every checkpoint of
    a training seed, so differences between checkpoints are paired;
  * per seed, cohort A selects the checkpoint with the smallest estimator, with the smallest
    consistency loss (the paper's rule) and with the smallest regret (a reference-based
    comparator); cohort B evaluates those fixed choices through paired regret differences;
  * the two lowest-regret checkpoints and the one with the largest pilot estimator movement
    are re-evaluated at p = 3e5;
  * at every late checkpoint the frozen-pilot evaluation is compared with the interacting one
    on the same cohort-A noise, against the candidate's own population mean path.
Per-ensemble moments of every scored cohort, refinement and frozen-pilot cell, with the
ensemble seeds and the population and pilot mean paths, are kept in
lqinventory/ensembles.npz. The cell, reference, selection, refinement and
frozen-pilot estimates and standard errors of the result, the bootstrap ones included
(control.BOOTSTRAP_SEED), can be recomputed from them, except E_ref and E_opt, whose residual
moments are not kept, and the identity-recheck rows, whose ensembles are not kept.
E_artifact is read from the inventory scoring artifact.
"""
from pathlib import Path
import time

import numpy as np
import torch

from mvfbsdej.lqinventory import model
from mvfbsdej.lqinventory import control
from ..common import results_io, cohort_runs
from ..common.cohorts import COHORTS, make_adapter
from ..common.rowchecks import check_split_artifact
from ..common.seeds import (INVENTORY_STREAM_FLOOR, check_distinct, inventory_cohort_seeds,
                            inventory_population_seeds, inventory_recheck_seeds, inventory_refine_seeds, pilot_seed)

PAPER = {
    # The checkpoints and scoring artifact of the inventory split-sample cohort that this study evaluates.
    "seeds": list(COHORTS["lqinventory"]["seeds"]),
    "budgets": list(COHORTS["lqinventory"]["budgets"]),
    "B_A": COHORTS["lqinventory"]["B_A"],
    "B_B": COHORTS["lqinventory"]["B_B"],
    "npart": 100_000,
    "ensembles_A": 16,
    "ensembles_B": 16,
    "n_boot": 2000,
    "refine_npart": 300_000,
    "refine_extra": [(3200, 2)],        # largest estimator movement between p = 1e4 and 1e5 in the pilot
    "population_size": 1_000_000,       # the candidate's own population mean path
    "population_ensembles": 4,
    "late": 3200,
    "identity_recheck": 2,              # largest square-completion |z| cells, fresh ensembles each
    "identity_recheck_ensembles": 64,
}
RESULT = "lqinventory/control.json"
ENSEMBLES = Path("lqinventory") / "ensembles.npz"


def budget_slot(budget):
    """The position of budget in the paper's budget list PAPER["budgets"]: the seed slot of its refinement and
    identity-recheck ensembles, whichever budgets a run requests and in whatever order."""
    if budget not in PAPER["budgets"]:
        raise ValueError(f"budget {budget!r} is not in the inventory budget list {PAPER['budgets']}, which assigns "
                         f"the refinement and recheck seed slots")
    return PAPER["budgets"].index(budget)


def cohort_seeds(s, seed, cohort):
    return inventory_cohort_seeds(seed, cohort, s["ensembles_" + cohort])


def refine_seeds(s, seed, budget):
    return inventory_refine_seeds(seed, budget_slot(budget), s["ensembles_A"])


def population_seeds(s, seed):
    return inventory_population_seeds(seed, s["population_ensembles"])


def recheck_seeds(s, seed, budget):
    return inventory_recheck_seeds(seed, budget_slot(budget), s["identity_recheck_ensembles"])


def check_streams(s):
    """The ensemble streams of every seed and budget of s are pairwise disjoint and lie above every numpy stream used
    elsewhere (all below 6e7)."""
    seeds, budgets = s["seeds"], s["budgets"]
    labelled = [(f"cohort {c} ensemble {k} of training seed {t}", q) for t in seeds for c in "AB"
                for k, q in enumerate(cohort_seeds(s, t, c))]
    labelled += [(f"{name} ensemble {k} of {b}_{t}", q) for t in seeds for b in budgets
                 for name, seeds_of in (("refinement", refine_seeds), ("identity recheck", recheck_seeds))
                 for k, q in enumerate(seeds_of(s, t, b))]
    labelled += [(f"population ensemble {k} of training seed {t}", q) for t in seeds
                 for k, q in enumerate(population_seeds(s, t))]
    check_distinct(labelled, "inventory_control_study")
    if min(q for _, q in labelled) < INVENTORY_STREAM_FLOOR:
        raise ValueError(f"inventory_control_study: an ensemble stream lies below {INVENTORY_STREAM_FLOOR:.0e}, among "
                         f"the other numpy streams")


# --- ensemble records and their summaries ---------------------------------------------------

def ensemble_reference(p, N, tau, npart, seed, rc):
    """The part of one independent ensemble that does not depend on the candidate: its noise, the particle
    Euler-FBSDE solution, and the record entries of that solution, of the discrete optimum and of the
    deterministic-mean Euler feedback."""
    R = p["R"]
    P, Pi, m = model.disc_riccati(p, N, tau)
    noise = model.simulate_noise(p, N, tau, npart, np.random.default_rng(seed))
    ref, opt = control.reference(p, N, tau, noise), control.optimal(p, N, tau, noise, rc)
    det = lambda i, x: (P[i] * (x - m[i]) + Pi[i] * m[i], np.zeros_like(x), np.zeros_like(x))
    Xd, Yd, _, _ = control.closed_loop(p, N, tau, noise, det)
    return dict(noise=noise, ref=ref, entries=dict(
        seed=int(seed), res_ref=control.residual_moments(p, N, tau, noise, ref),
        res_opt=control.residual_moments(p, N, tau, noise, opt),
        J_ref=control.cost(p, N, tau, ref["X"], ref["Y"]), J_opt=control.cost(p, N, tau, opt["X"], opt["Y"]),
        J_ref_det=control.cost(p, N, tau, Xd, Yd),
        regret_sq_ref=control.regret_sq(ref["X"], -ref["Y"][:, :N] / R, tau, rc),
        regret_sq_opt=control.regret_sq(opt["X"], -opt["Y"][:, :N] / R, tau, rc)))


def candidate_record(p, N, tau, field, rc, shared):
    """The record of one ensemble for the candidate field on the noise of shared = ensemble_reference(...)."""
    noise = shared["noise"]
    X, Y, Zd, Ud = control.closed_loop(p, N, tau, noise, field)
    cand = dict(X=X, Y=Y, Zd=Zd, Ud=Ud)
    J = control.cost(p, N, tau, X, Y)
    return dict(shared["entries"], res=control.residual_moments(p, N, tau, noise, cand),
                err=control.error_moments(p, cand, shared["ref"]), J=J,
                regret_sq=control.regret_sq(X, -Y[:, :N] / p["R"], tau, rc),
                regret_paired=J - shared["entries"]["J_opt"])


def ensemble_record(p, N, tau, field, npart, seed, rc):
    """One independent ensemble: the candidate, the particle Euler-FBSDE solution, the discrete optimum and the
    deterministic-mean Euler feedback, all on the same noise."""
    return candidate_record(p, N, tau, field, rc, ensemble_reference(p, N, tau, npart, seed, rc))


def summarise(tau, recs, n_boot):
    """The candidate's aggregates over independent ensembles, with bootstrap standard errors for every statistic that
    takes a time maximum."""
    res, err = [r["res"] for r in recs], [r["err"] for r in recs]
    components = control.tuple_error_components(err, tau)
    E, L = control.estimator_value(res), control.loss_value(res, tau)
    D = components["D_X"] + components["D_Y"] + components["D_Z"] + components["D_U"]
    reg, reg_se = control.mean_se([r["regret_sq"] for r in recs])
    E_se, D_se, L_se = control.summary_se(res, err, tau, n_boot)
    out = dict(E=E, E_se=E_se, D=D, D_se=D_se, D_components=components, L=L, L_se=L_se,
               regret=reg, regret_se=reg_se)
    for k, v in (("regret_paired", [r["regret_paired"] for r in recs]),
                 ("identity_paired_minus_sq", [r["regret_paired"] - r["regret_sq"] for r in recs]),
                 ("J", [r["J"] for r in recs])):
        out[k], out[k + "_se"] = control.mean_se(v)
    return out


def reference_summary(recs):
    """The aggregates of the ensembles' own Euler reference and discrete optimum, which do not depend on the
    candidate: their estimators, the reference regret, the deterministic-mean feedback's cost change and J_opt."""
    out = dict(E_ref=control.estimator_value([r["res_ref"] for r in recs]),
               E_opt=control.estimator_value([r["res_opt"] for r in recs]))
    for k, v in (("regret_ref", [r["regret_sq_ref"] for r in recs]),
                 ("ref_det_minus_ref", [r["J_ref_det"] - r["J_ref"] for r in recs]),
                 ("J_opt", [r["J_opt"] for r in recs])):
        out[k], out[k + "_se"] = control.mean_se(v)
    out["regret_opt_max"] = float(max(r["regret_sq_opt"] for r in recs))
    return out


def net_field(net, N, device):
    """(Y, Zd, Ud) of the network at node i on the ensemble state, copied to the CPU and widened to float64 there."""
    def field(i, x):
        with torch.no_grad():
            Y, Z, U = net(i / N, torch.tensor(x, dtype=torch.float32, device=device).reshape(-1, 1))
        wide = lambda a: a.reshape(-1).cpu().numpy().astype(np.float64)
        if i == N:
            return wide(Y), None, None
        return wide(Y), wide(Z), wide(U)
    return field


def net_value(net, N, device):
    """Y of the network at node i on the ensemble state, selected before the copy to the CPU and the widening to
    float64 so that Z and U are never transferred."""
    def value(i, x):
        with torch.no_grad():
            Y = net(i / N, torch.tensor(x, dtype=torch.float32, device=device).reshape(-1, 1))[0]
        return Y.reshape(-1).cpu().numpy().astype(np.float64)
    return value


def mean_paths(p, N, tau, value, npart, seed):
    """Empirical mean paths of X and Y for one interacting ensemble under the feedback value(i, x) = Y, keeping only
    the current state."""
    noise = model.simulate_noise(p, N, tau, npart, np.random.default_rng(seed))
    x = noise["x0"].copy()
    mX, mY = np.empty(N + 1), np.empty(N + 1)
    for i in range(N + 1):
        y = value(i, x)
        mX[i], mY[i] = x.mean(), y.mean()
        if i < N:
            x = model.forward_step(p, x, y, mX[i], tau, noise["dW"][:, i], noise["dNc"][:, i])
    return mX, mY


def pack(recs, prefix, arrays):
    """Per-ensemble moments of a cohort into the npz dictionary."""
    for k in ("r0", "rT", "CX", "CY", "rho2"):
        arrays[f"{prefix}__{k}"] = np.array([r["res"][k] for r in recs])
    for k in ("X", "Y", "Z", "U"):
        arrays[f"{prefix}__err{k}"] = np.array([r["err"][k] for r in recs])
    for k in ("J", "J_ref", "J_opt", "J_ref_det", "regret_sq", "regret_paired", "regret_sq_ref", "regret_sq_opt", "seed"):
        arrays[f"{prefix}__{k}"] = np.array([r[k] for r in recs])


def selection(cells, arrays, seeds):
    """Per seed: choices fixed on cohort A, judged on cohort B through paired regret differences, each with its
    Monte Carlo standard error."""
    rows = []
    for seed in seeds:
        cs = sorted([c for c in cells if c["train_seed"] == seed], key=lambda c: c["budget"])
        pick = {crit: cs[int(np.argmin([c["A"][crit] for c in cs]))]["budget"] for crit in ("E", "L", "regret")}
        regB = {c["budget"]: arrays[f"{c['budget']}_{seed}__B__regret_sq"] for c in cs}
        row = dict(train_seed=seed, picks=pick)
        for crit, b in pick.items():
            row[f"regret_B_{crit}"], row[f"regret_B_{crit}_se"] = control.mean_se(regB[b])
        for x, y in (("E", "regret"), ("L", "regret"), ("E", "L")):
            row[f"diff_{x}_minus_{y}"], row[f"diff_{x}_minus_{y}_se"] = control.mean_se(regB[pick[x]] - regB[pick[y]])
        rows.append(row)
    return dict(rows=rows)


def refine_targets(cells, extra):
    """The two lowest cohort-A regrets and the largest pilot estimator movement."""
    ranked = sorted(cells, key=lambda c: c["A"]["regret"])
    targets = [(c["budget"], c["train_seed"]) for c in ranked[:2]]
    return targets + [tuple(t) for t in extra if tuple(t) not in targets]


def refinement_shifts(row, cells):
    """Relative shift and z-score of each refined estimate of row against the same cell's cohort B at p = 1e5,
    which played no part in choosing the targets."""
    hi = row["summary"]
    lo = next(c for c in cells if (c["budget"], c["train_seed"]) == (row["budget"], row["train_seed"]))["B"]
    shifts = {}
    for q in ("E", "D", "L", "regret"):
        d, se = hi[q] - lo[q], float(np.hypot(hi[q + "_se"], lo[q + "_se"]))
        shifts[q] = dict(rel=d / lo[q], z=d / se)
    return shifts


def frozen_cell(s, adapter, net, seed, scored, arrays, device):
    """Frozen-pilot against interacting scoring at a late checkpoint, paired on the cohort-A noise.

    Scored frozen at the pilot path, at the candidate's own population mean estimate and at each
    independent population path, whose spread carries the estimate's sampling error into the comparison.
    """
    p, N, late, n_pop = adapter.p, adapter.N, s["late"], s["population_ensembles"]
    tau = p["T"] / N
    field, value = net_field(net, N, device), net_value(net, N, device)
    pops = [mean_paths(p, N, tau, value, s["population_size"], q) for q in population_seeds(s, seed)]
    mX_inf, mY_inf = np.mean([q[0] for q in pops], axis=0), np.mean([q[1] for q in pops], axis=0)
    with torch.no_grad():
        fsA = adapter.evaluation.pilot_stats(net, adapter.make_model_batch(pilot_seed(seed), s["B_A"]))
    # Per cohort ensemble: [interacting, frozen at the pilot path, frozen at the population mean,
    # frozen at each independent population path].
    trip = []
    for q in cohort_seeds(s, seed, "A"):
        noise = model.simulate_noise(p, N, tau, s["npart"], np.random.default_rng(q))
        X, Y, Zd, Ud = control.closed_loop(p, N, tau, noise, field)
        r = [control.residual_moments(p, N, tau, noise, dict(X=X, Y=Y, Zd=Zd, Ud=Ud))]
        for mX, mY in [(fsA.stats["mX"], fsA.stats["mY"]), (mX_inf, mY_inf)] + pops:
            Xf, Yf, Zf, Uf = control.closed_loop(p, N, tau, noise, field, mean_path=mX)
            r.append(control.residual_moments(p, N, tau, noise, dict(X=Xf, Y=Yf, Zd=Zf, Ud=Uf), means=(mX, mY)))
        trip.append(r)
    Ev = [control.estimator_value([t[j] for t in trip]) for j in range(3)]
    E_each = [control.estimator_value([t[3 + k] for t in trip]) for k in range(n_pop)]
    pop_se = float(np.std(E_each, ddof=1) / np.sqrt(n_pop))

    def difference_se(left, right):
        """Bootstrap SE of E[left] - E[right] over the cohort ensembles, combined with the population estimate's SE."""
        def difference(sample):
            return control.estimator_value([t[left] for t in sample]) - control.estimator_value([t[right] for t in sample])
        se = control.bootstrap_se(trip, difference, s["n_boot"])
        return float(np.hypot(se, pop_se))

    row = dict(train_seed=seed, budget=late, E_interacting=Ev[0], E_frozen_pilot=Ev[1], E_frozen_population=Ev[2],
               E_artifact=scored[(late, seed)]["E_pi_plugin"],
               E_frozen_each_population_path=E_each, population_estimate_se_in_E=pop_se,
               pilot_minus_population_se=difference_se(1, 2),
               interacting_minus_population_se=difference_se(0, 2),
               pilot_path_error_max=float(np.max(np.abs(fsA.stats["mX"] - mX_inf))),
               population_mean_se_max=float(np.max(np.std([q[0] for q in pops], axis=0, ddof=1)) / np.sqrt(n_pop)))
    key = f"{late}_{seed}"
    arrays[f"{key}__pop_mX"], arrays[f"{key}__pop_mY"] = np.array([q[0] for q in pops]), np.array([q[1] for q in pops])
    arrays[f"{key}__pilot_mX"], arrays[f"{key}__pilot_mY"] = fsA.stats["mX"], fsA.stats["mY"]
    names = ["interacting", "pilot", "population"] + [f"population_{k}" for k in range(n_pop)]
    for j, nm in enumerate(names):
        for k in ("r0", "rT", "CX", "CY", "rho2"):
            arrays[f"{key}__frozen__{nm}__{k}"] = np.array([t[j][k] for t in trip])
    print(f"  frozen {key}: E int {Ev[0]:.3e}  frozen pilot {Ev[1]:.3e}  frozen own {Ev[2]:.3e}  "
          f"pilot-own {Ev[1] - Ev[2]:+.2e}+-{row['pilot_minus_population_se']:.1e}  "
          f"int-own {Ev[0] - Ev[2]:+.2e}+-{row['interacting_minus_population_se']:.1e}  "
          f"(artifact {row['E_artifact']:.4e})", flush=True)
    return row


def identity_recheck(s, cells, p, N, tau, load, device, rc):
    """The distinct checkpoints with the largest square-completion |z| (over cohorts A and B), each rechecked once on
    identity_recheck_ensembles fresh ensembles; the cohort of that largest |z| labels the row."""
    both = [(abs(c[k]["identity_paired_minus_sq"]) / c[k]["identity_paired_minus_sq_se"], c["budget"], c["train_seed"], k)
            for c in cells for k in "AB"]
    largest = {}
    for entry in sorted(both, reverse=True):
        largest.setdefault(entry[1:3], entry)
    rows = []
    for z, budget, seed, cohort in list(largest.values())[:s["identity_recheck"]]:
        net = load(budget, seed)
        field = net_field(net, N, device)
        recs = [ensemble_record(p, N, tau, field, s["npart"], q, rc)
                for q in recheck_seeds(s, seed, budget)]
        d = np.array([r["regret_paired"] - r["regret_sq"] for r in recs])
        m, se = control.mean_se(d)
        rows.append(dict(budget=budget, train_seed=seed, cohort=cohort, z_in_cohort=z, fresh_ensembles=len(recs),
                         diff=m, diff_se=se, z_fresh=m / se, fraction_positive=float(np.mean(d > 0)),
                         regret=control.mean_se([r["regret_sq"] for r in recs])[0]))
        print(f"  identity recheck {budget}_{seed} (cohort {cohort}, z {z:.2f}): fresh diff {m:+.3e}+-{se:.1e} "
              f"(z {m / se:+.2f})", flush=True)
        del net
    return rows


def worst_bound_violation(cells, B, constants):
    """The evaluation (budget, train seed, cohort) with the smallest bound / regret among those whose estimated regret
    exceeds the estimated bound of Proposition 6.2(ii), as a dict with the two values; None when the bound holds."""
    worst = None
    for c in cells:
        for k in "AB":
            bound = control.regret_bound(constants["C_inv"], c[k]["E"], B)
            if c[k]["regret"] > bound and (worst is None or bound / c[k]["regret"] < worst["bound"] / worst["regret"]):
                worst = dict(budget=c["budget"], train_seed=c["train_seed"], cohort=k, regret=c[k]["regret"], bound=bound)
    return worst


def make_checks(cells, reference, B, constants):
    """Diagnostics of a study result over both cohorts of every cell: the identity and reference z-scores, the
    estimator regret bound of Proposition 6.2(ii) with its slack (bound / measured regret) and the number
    of cohort-A checkpoints with regret below B."""
    both = [c[k] for c in cells for k in "AB"]
    refs = [r for by_cohort in reference.values() for r in by_cohort.values()]
    bound_E = [control.regret_bound(constants["C_inv"], s["E"], B) for s in both]
    zid = [s["identity_paired_minus_sq"] / s["identity_paired_minus_sq_se"] for s in both]
    return dict(
        identity_max_abs_z=float(max(abs(z) for z in zid)), identity_signed_z_mean=float(np.mean(zid)),
        identity_signed_z_sd=float(np.std(zid, ddof=1)),
        reference_regret_vs_B_max_abs_z=float(max(abs(r["regret_ref"] - B) / r["regret_ref_se"] for r in refs)),
        E_reference_max=float(max(r["E_ref"] for r in refs)), regret_optimum_max=float(max(r["regret_opt_max"] for r in refs)),
        E_bound_holds=all(s["regret"] <= b for s, b in zip(both, bound_E)),
        E_bound_slack=[float(min(b / s["regret"] for s, b in zip(both, bound_E))),
                       float(max(b / s["regret"] for s, b in zip(both, bound_E)))],
        regret_below_B=sum(c["A"]["regret"] < B for c in cells))


def config_record(s, N):
    """The settings of the study that the result records under _config, for the settings s on a grid of N steps."""
    return dict(N=N, npart=s["npart"], ensembles_A=s["ensembles_A"], ensembles_B=s["ensembles_B"], seeds=s["seeds"],
                budgets=s["budgets"], B_A=s["B_A"], B_B=s["B_B"], n_boot=s["n_boot"],
                refine_npart=s["refine_npart"], refine_extra=[list(t) for t in s["refine_extra"]],
                population_size=s["population_size"], population_ensembles=s["population_ensembles"],
                late=s["late"], identity_recheck=s["identity_recheck"],
                identity_recheck_ensembles=s["identity_recheck_ensembles"])


def score(settings, results_dir, checkpoints_dir, device):
    """Evaluate every saved inventory checkpoint under checkpoints_dir as a closed-loop control, against the inventory
    scoring artifact in results_dir; write the study result and its per-ensemble moments under results_dir."""
    s = settings
    check_streams(s)
    budgets = s["budgets"]
    if s["late"] not in budgets:
        raise ValueError(f"inventory_control_study: the late checkpoint {s['late']} is not one of the budgets {budgets}")
    adapter = make_adapter("lqinventory")
    cohort_runs.read_index(adapter, s["seeds"], budgets, checkpoints_dir)
    art_path = cohort_runs.scores_path(results_dir, adapter.name)
    art = results_io.read_json(art_path)
    check_split_artifact(art, budgets, s["seeds"], s["B_A"], s["B_B"], where=art_path, benchmark=adapter.name)
    scored = {(r["budget"], r["train_seed"]): r for r in art["rows"]}
    p, N = adapter.p, adapter.N
    tau = p["T"] / N
    consts = control.bound_constants(p, N, tau)
    if not consts["conditions_hold"]:
        raise ValueError(f"bound conditions fail on this grid: {consts}")

    def load(budget, seed):
        return cohort_runs.load_cell(adapter, checkpoints_dir, device, budget=budget,
                                    seed=seed)

    rc = control.control_riccati(p, N, tau)
    t0 = time.time()
    cells, reference, arrays = [], {}, {}
    for seed in s["seeds"]:
        # An ensemble's noise, Euler reference and optimum depend on the training seed only: each is built once and
        # every checkpoint of the seed is evaluated on it, one ensemble alive at a time.
        nets = [load(budget, seed) for budget in budgets]
        fields = [net_field(net, N, device) for net in nets]
        recs = {(budget, cohort): [] for budget in budgets for cohort in "AB"}
        for cohort in "AB":
            for q in cohort_seeds(s, seed, cohort):
                shared = ensemble_reference(p, N, tau, s["npart"], q, rc)
                for budget, field in zip(budgets, fields):
                    recs[(budget, cohort)].append(candidate_record(p, N, tau, field, rc, shared))
                del shared
        # Every budget of the seed shares each ensemble's reference and optimum: summarise them once.
        reference[str(seed)] = {cohort: reference_summary(recs[(budgets[0], cohort)]) for cohort in "AB"}
        for budget in budgets:
            key = f"{budget}_{seed}"
            cell = dict(budget=budget, train_seed=seed)
            for cohort in "AB":
                cell[cohort] = summarise(tau, recs[(budget, cohort)], s["n_boot"])
                pack(recs[(budget, cohort)], f"{key}__{cohort}", arrays)
            cells.append(cell)
            A = cell["A"]
            print(f"  {key:>7}: E {A['E']:.3e}+-{A['E_se']:.1e}  D {A['D']:.3e}  L {A['L']:.3e}  regret {A['regret']:.3e}"
                  f"+-{A['regret_se']:.1e}  B-cohort regret {cell['B']['regret']:.3e}  [{time.time() - t0:.0f}s]", flush=True)
        del nets, fields, recs
    # Refinement: the chosen cells re-evaluated at refine_npart.
    refinement = []
    for budget, seed in refine_targets(cells, s["refine_extra"]):
        net = load(budget, seed)
        recs = [ensemble_record(p, N, tau, net_field(net, N, device), s["refine_npart"], q, rc)
                for q in refine_seeds(s, seed, budget)]
        hi = dict(summarise(tau, recs, s["n_boot"]), **reference_summary(recs))
        pack(recs, f"{budget}_{seed}__refine", arrays)
        row = dict(budget=budget, train_seed=seed, npart=s["refine_npart"],
                   B=control.baseline_B(p, N, tau, s["refine_npart"]), summary=hi)
        refinement.append(row)
        print(f"  refine {budget}_{seed} at p={s['refine_npart']} against cohort B: " + "  ".join(
            f"{q} {v['rel']:+.1%} (z {v['z']:+.1f})" for q, v in refinement_shifts(row, cells).items()), flush=True)
        del net
    # Frozen-pilot against interacting scoring at the late checkpoint of every seed.
    frozen = []
    for seed in s["seeds"]:
        net = load(s["late"], seed)
        frozen.append(frozen_cell(s, adapter, net, seed, scored, arrays, device))
        del net
    recheck = identity_recheck(s, cells, p, N, tau, load, device, rc)
    payload = dict(
        experiment="inventory_control_study",
        _config=config_record(s, N),
        constants=consts, B=control.baseline_B(p, N, tau, s["npart"]), B_population=control.baseline_B(p, N, tau, np.inf),
        cells=cells, reference=reference, selection=selection(cells, arrays, s["seeds"]), refinement=refinement,
        frozen_pilot=frozen,
        identity_recheck=recheck)
    checks = make_checks(cells, reference, payload["B"], payload["constants"])
    # Both sides of the bound are particle estimates. A run in which it fails does not reproduce the manuscript's
    # statement that it holds in every evaluation, so nothing is written.
    if not checks.pop("E_bound_holds"):
        w = worst_bound_violation(cells, payload["B"], payload["constants"])
        raise RuntimeError(f"inventory_control_study: the estimated regret exceeds the estimated bound of Proposition "
                           f"6.2(ii) in some evaluation of this run (smallest bound / regret "
                           f"{checks['E_bound_slack'][0]:.3g}, at budget {w['budget']}, train seed {w['train_seed']}, "
                           f"cohort {w['cohort']}: regret {w['regret']:.6e}, bound {w['bound']:.6e}); "
                           f"no result is written")
    out = Path(results_dir) / RESULT
    results_io.write_json(str(out), payload)
    results_io.write_npz(str(Path(results_dir) / ENSEMBLES), arrays, compressed=True)
    print(f"wrote {out}  checks {checks}", flush=True)
    return out
