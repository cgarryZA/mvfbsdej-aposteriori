"""State-nonlinear fully coupled benchmark: reference tables, neural training and scoring against the reference.

The reference approximates the Euler solution on the candidate's grid (N = 40) and is built by
mvfbsdej.methods.tabulated_euler; its resolution is separate from the
training configuration, so saved checkpoints can be rescored against a refined reference.
"""
import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import reference_io
from ..common import results_io, cohort_runs
from ..common.cohorts import SCORING_PATHS
from ..common.rowchecks import (cell_key, cell_rows, check_checkpoint_ids, cohort_grid, check_split_artifact,
                                check_split_rows)
from mvfbsdej.methods import neural, split_sample
from mvfbsdej import state_nonlinear as SN
from mvfbsdej.methods import tabulated_euler as TE
from mvfbsdej.util import error_components
from ..common.statistics import centred_log_corr, pearson
from ..common.reporting import format_corr
from ..linear.cohorts import NeuralLinearCohort
from . import reference_validation as RV
from ..common.seeds import STATE_VALIDATION_SEED

# The published production and finer reference resolutions. A resolution in the settings that omits a field takes it
# from PRODUCTION, whatever production resolution the settings give.
PRODUCTION = {"dx": 0.005, "L": 12.0, "Q": 64, "tail_tol": 1e-14, "root_tol": 1e-12}
FINER = {"dx": 0.0025, "L": 16.0, "Q": 128, "tail_tol": 1e-16, "root_tol": 1e-13}


def _vary(axis, values):
    """The ladder levels of one axis: the production dx, L and Q with the field axis set to each value in turn."""
    return [dict({k: PRODUCTION[k] for k in ("dx", "L", "Q")}, **{axis: v}) for v in values]


def _reference_config(level):
    """The ReferenceConfig of one resolution of the settings, with the fields it omits from PRODUCTION."""
    return TE.ReferenceConfig(**dict(PRODUCTION, **level))


# The reference ladder refines each axis with the others held at the reported level. The analytic
# tolerance bounds the exact linear family; the projection limits are numerical regression limits for
# this fixed unit-scale benchmark, not a bound on the global reference error.
PAPER = {
    "N": 40,
    "seeds": [0, 1, 2, 3, 4],
    "budgets": [0, 100, 400, 800, 1600, 3200],
    "batch": 2048,
    "B_B": SCORING_PATHS,
    "reference": dict(PRODUCTION),
    "finer": dict(FINER),
    "ladder": {
        "dx": _vary("dx", (0.02, 0.01, 0.005, 0.0025)),
        "Q": _vary("Q", (32, 64, 128)),
        "L": _vary("L", (12.0, 16.0)),
    },
    "validation_seed": STATE_VALIDATION_SEED,   # driving stream of the reference-to-reference comparisons
    "validation_paths": 100_000,
    "analytic_tol": 1e-11,
    "projection_tol": 1e-8,
    "integration_change_tol": 1e-10,
    "sensitivity_target": 1e-6,
    "direct_target": 5e-3,
}
RESULT = "state_nonlinear/study.json"
REFERENCE = Path("state_nonlinear") / "reference"
VALIDATION = REFERENCE / "validation.json"


def compute(settings, results_dir):
    """Build and validate the reference ladder; save the reported and finer tables and the validation record under results_dir."""
    ladder = {axis: [_reference_config(c) for c in levels] for axis, levels in settings["ladder"].items()}
    return RV.build_and_validate(settings, _reference_config(settings["reference"]),
                                 _reference_config(settings["finer"]), ladder,
                                 Path(results_dir) / REFERENCE, Path(results_dir) / VALIDATION)


# --- neural experiment ----------------------------------------------------------------

def _rollout(net, md, frozen):
    return neural.state_nonlinear_rollout(net, md)


class StateNonlinearCohort(NeuralLinearCohort):
    """The neural cohort of the state-nonlinear benchmark, trained as the linear validation cohort and scored without
    a pilot against reference, the saved tables of mvfbsdej.methods.tabulated_euler on the cohort's grid (None for
    training and loading only)."""

    evaluation = split_sample.Evaluation(pilot_stats=None, rollout=_rollout, score_E=SN.score_E, true_D=SN.true_D)

    def __init__(self, reference=None, **kwargs):
        super().__init__(name="state_nonlinear", p=SN.DEFAULT, training_loss=SN.training_loss, **kwargs)
        if reference is not None and (reference.N != self.N or abs(reference.tau - self.tau) > 1e-15
                                      or reference.p != self.p):
            raise ValueError("the reference grid or coefficients differ from the cohort's")
        self.reference = reference

    def _driving(self, seed, n):
        return SN.draw_driving(self.p, self.N, self.tau, n, np.random.default_rng(seed))

    def build_reference(self, dW, dNc, x0):
        """The reference tuple on the float32-exact driving inputs (dW, dNc, x0), simulated from the tables."""
        if self.reference is None:
            raise ValueError("the state-nonlinear cohort has no reference tables to score against")
        return self.reference.simulate(dW, dNc, x0)


def _adapter(settings, reference=None):
    return StateNonlinearCohort(reference, N=settings["N"], batch=settings["batch"])


def train(settings, results_dir, device):
    """Train every seed from scratch and write the checkpoints and their index under results_dir."""
    cohort_runs.train_cohort(_adapter(settings), settings["seeds"], settings["budgets"], results_dir, device)


def _components(cand, exact, p, tau):
    """The four candidate-dependent terms of D_pi; with M = 0 the fifth, D_M, is the reference's martingale floor,
    which the study records once per seed."""
    parts = error_components(cand.Xh, cand.Yh, cand.Zh, cand.Uh, 0.0, exact, p["nu1"], tau)
    del parts["D_M"]
    return parts


def _D_pi(comp, floor):
    """D_pi as the one ordered sum D_X + D_Y + D_Z + D_U + D_M."""
    return sum((*comp.values(), floor))


def join_rows(study, art):
    """The study rows joined with the scored rows of the cohort artifact art, sorted by (seed, budget), after checking
    that art is the scored state_nonlinear cohort of the study's configuration (no pilot, the study's B_B and N, each
    row on its own cell's checkpoint) and that both hold the same unique (seed, budget) cells."""
    cfg = study["_config"]
    check_split_artifact(art, cfg["budgets"], cfg["seeds"], None, cfg["B_B"], "the scored cohort",
                         benchmark="state_nonlinear")
    if art.get("N") != cfg["N"]:
        raise ValueError(f"the scored cohort (N={art.get('N')}) is not the study's (N={cfg['N']})")
    want = {(s, b) for b, s in cohort_grid(cfg["seeds"], cfg["budgets"], "the study configuration")}
    check_checkpoint_ids(study["rows"], "the study rows")
    study_rows, scored = (cell_rows(rows, lambda r: (r.get("train_seed"), r.get("budget")), want,
                                    f"the {label} rows by (seed, budget)")
                          for label, rows in (("study", study["rows"]), ("scored", art["rows"])))
    fields = ("E_pi_plugin", "D_pi")
    return [dict(study_rows[k], **{f: scored[k][f] for f in fields}) for k in sorted(want)]


def summarise(rows, cfg, floor):
    """The reported summary of every joined row (sorted by seed, budget), with the martingale floor {seed: value} of
    the scoring paths; the initial and final means are at the smallest and largest training budget, whatever order
    cfg lists them in; a zero E_pi_plugin or D_pi, where the effectivity or its logarithm is undefined, raises
    ValueError naming the cell."""
    seeds, budgets = cfg["seeds"], sorted(cfg["budgets"])
    zero = [(r["train_seed"], r["budget"]) for r in rows if r["E_pi_plugin"] == 0 or r["D_pi"] == 0]
    if zero:
        raise ValueError(f"state_nonlinear: E_pi_plugin or D_pi is 0 at (seed, budget) {zero[:5]}, where the "
                         f"effectivity and its log-scale correlations are undefined")
    ratio = np.array([r["D_pi"] / r["E_pi_plugin"] for r in rows])
    logE, logD = np.log([r["E_pi_plugin"] for r in rows]), np.log([r["D_pi"] for r in rows])
    first = [next(r for r in rows if (r["train_seed"], r["budget"]) == (s, budgets[0])) for s in seeds]
    last = [next(r for r in rows if (r["train_seed"], r["budget"]) == (s, budgets[-1])) for s in seeds]
    mean = lambda rs, k: float(np.mean([r[k] for r in rs]))
    return dict(cells=len(rows), effectivity_min=float(ratio.min()), effectivity_max=float(ratio.max()),
                effectivity_median=float(np.median(ratio)), pooled_loglog_corr=pearson(logE, logD),
                detrended_corr=results_io.finite_or_none(centred_log_corr(
                    [r["E_pi_plugin"] for r in rows], [r["D_pi"] for r in rows], [r["budget"] for r in rows])),
                mean_E_initial=mean(first, "E_pi_plugin"), mean_E_final=mean(last, "E_pi_plugin"),
                mean_D_initial=mean(first, "D_pi"), mean_D_final=mean(last, "D_pi"),
                mean_M_floor=float(np.mean([floor[str(s)] for s in seeds])))


def _check_D(key, fresh, cached):
    """Raise unless the decomposed D_pi is finite and agrees with the scored one to 1e-9 relative."""
    if not np.isfinite(fresh) or abs(fresh - cached) > 1e-9 * max(abs(cached), 1e-300):
        raise ValueError(f"{key}: recomputed D_pi {fresh!r} differs from the scored {cached!r}")


def _precision_check(adapter, net, md, exact, fs):
    """The same checkpoint on the same driving values with the net and rollout in float64."""
    ev = adapter.evaluation
    net64 = copy.deepcopy(net).double()
    md64 = split_sample.ModelData(dW=md.dW.astype(np.float64), dNc=md.dNc.astype(np.float64),
                                  x0=md.x0.astype(np.float64), N=md.N, tau=md.tau, params=md.params)
    with torch.no_grad():
        cand = ev.rollout(net64, md64, fs)
    E64 = float(ev.score_E(cand, fs, md64)["E_pi"])
    D64 = float(ev.true_D(cand, exact, md64))
    return dict(E_pi_float64=E64, D_pi_float64=D64)


class _CellDiagnostics:
    """The study rows of the scored cells, built cell by cell as scored_artifact visits them (``visit``), with each
    seed's martingale floor and production-versus-finer D_pi (floor_rows, ref_rows) and the float64 precision check of
    the cell precision_cell = (seed, budget). The finer tables are simulated once per seed, on the scoring batch of
    its first visited cell, and kept only until the next seed."""

    def __init__(self, adapter, finer, device, precision_cell):
        self.adapter, self.finer, self.device, self.precision_cell = adapter, finer, device, precision_cell
        self.rows, self.floor_rows, self.ref_rows, self.precision = [], {}, {}, None
        self._finer_seed = self._finer_exact = self._finer_floor = None

    def _start_seed(self, seed, md, exact):
        """Simulate the finer tables on the driving values of the seed's scoring batch md, on which exact is the
        production reference, and record the seed's martingale floor and reference-to-reference D_pi."""
        N, tau, nu1 = self.adapter.N, self.adapter.tau, self.adapter.p["nu1"]
        self.floor_rows[seed] = float(np.mean(exact["M"][:, N] ** 2))
        dW, dNc = md.dW.astype(float), md.dNc.astype(float)
        x0 = md.x0.ravel().astype(float)
        self._finer_seed, self._finer_exact = seed, self.finer.simulate(dW, dNc, x0)
        self._finer_floor = float(np.mean(self._finer_exact["M"][:, N] ** 2))
        self.ref_rows[seed] = TE.coupled_dpi(exact, self._finer_exact, N, tau, nu1)

    def visit(self, sc, net, md, exact, cand):
        """Append the study row of one scored cell, from the candidate and scoring batch of the scored row sc."""
        adapter, N, tau = self.adapter, self.adapter.N, self.adapter.tau
        seed, budget = sc["train_seed"], sc["budget"]
        if self._finer_seed != seed:
            self._start_seed(seed, md, exact)
        comp = _components(cand, exact, adapter.p, tau)
        D = _D_pi(comp, self.floor_rows[seed])
        _check_D(cell_key(budget, seed), D, sc["D_pi"])
        x = neural.on_device(md, self.device)
        L = float(adapter.training_loss(net, adapter.p, N, tau, x.x0, x.dW, x.dNc))
        row = dict(budget=budget, train_seed=seed, components=comp, L_consistency=L,
                   max_abs_X=float(np.max(np.abs(cand.Xh))))
        # Direct sensitivity: the same candidate against the finer tables, and the triangle-
        # inequality bound |D' - D|/D <= 2 sqrt(delta/D) + delta/D with delta = D_pi(R_prod, R_finer).
        D_f = _D_pi(_components(cand, self._finer_exact, adapter.p, tau), self._finer_floor)
        delta = self.ref_rows[seed]["D_pi"]
        rel, bound = abs(D_f - D) / D, 2.0 * np.sqrt(delta / D) + delta / D
        row["D_pi_vs_finer"] = dict(D_pi=D_f, rel_change=rel, triangle_bound=bound)
        if self.precision is None and (seed, budget) == self.precision_cell:
            self.precision = dict(train_seed=seed, budget=budget,
                                  **_precision_check(adapter, net, md, exact, split_sample.no_pilot_stats()))
        self.rows.append(row)


def score(settings, results_dir, checkpoints_dir, device):
    """Score the checkpoints under checkpoints_dir against the validated reference tables saved beside them; write the
    scoring artifact and the study result under results_dir."""
    N, budgets, B_B = settings["N"], settings["budgets"], settings["B_B"]
    seeds = settings["seeds"]
    cohort_grid(seeds, budgets, "state-nonlinear scoring request")
    ref_dir = Path(checkpoints_dir) / REFERENCE
    adapter = _adapter(settings, reference_io.load_reference(str(ref_dir / "production.npz")))
    index = cohort_runs.read_index(adapter, seeds, budgets, checkpoints_dir)
    val = RV.load_validation(str(Path(checkpoints_dir) / VALIDATION), settings)
    RV.check_reference_record(adapter.reference, val["saved"]["production"], "production")
    finer = reference_io.load_reference(str(ref_dir / "finer.npz"))
    RV.check_reference_record(finer, val["saved"]["finer"], "finer")

    diag = _CellDiagnostics(adapter, finer, device, precision_cell=(seeds[0], max(budgets)))
    art = cohort_runs.scored_artifact(adapter, index, None, B_B, checkpoints_dir, device, visit=diag.visit)
    rows, floor_rows, ref_rows, precision = diag.rows, diag.floor_rows, diag.ref_rows, diag.precision
    scored_rows = art["rows"]
    scored = {(r["budget"], r["train_seed"]): r for r in scored_rows}
    check_split_rows(scored_rows, budgets, seeds, where=adapter.name)
    rows.sort(key=lambda r: (r["train_seed"], r["budget"]))
    min_D = min(r["D_pi"] for r in scored_rows)
    reference = dict(config=asdict(adapter.reference.cfg),
                     martingale_floor_on_scoring_paths={str(s): floor_rows[s] for s in seeds})
    worst = max(ref_rows[s]["D_pi"] for s in seeds)
    direct = [r["D_pi_vs_finer"] for r in rows]
    target, direct_target = settings["sensitivity_target"], settings["direct_target"]
    direct_max = max(d["rel_change"] for d in direct)
    violations = sum(not d["rel_change"] <= d["triangle_bound"] for d in direct)
    reference["sensitivity_on_scoring_paths"] = dict(
        finer_config=asdict(finer.cfg),
        D_pi_production_vs_finer={str(s): ref_rows[s] for s in seeds},
        min_reported_candidate_D_pi=min_D, target=target,
        direct_max_rel_change=direct_max, direct_target=direct_target)
    reference["precision_check"] = precision
    sens = reference["sensitivity_on_scoring_paths"]
    if not (worst / min_D <= target and direct_max <= direct_target) or violations:
        raise RuntimeError(f"reference sensitivity criteria failed on the scoring paths: {sens}, worst D_pi {worst!r}, "
                           f"triangle-bound violations {violations}")
    config = dict(N=N, seeds=seeds, budgets=budgets, B_B=B_B)
    if "training" in index["_config"]:      # an index written before training was recorded leaves the batch unknown
        config["batch"] = index["_config"]["training"]["batch"]
    payload = dict(
        experiment="state_nonlinear_study",
        _config=config,
        reference=reference, rows=rows, fingerprint=cohort_runs.fingerprint(device))
    out = Path(results_dir) / RESULT
    s = summarise(join_rows(payload, art), payload["_config"], reference["martingale_floor_on_scoring_paths"])
    results_io.write_json(str(out), payload)
    results_io.write_json(cohort_runs.scores_path(results_dir, adapter.name), art)
    print(f"wrote {out}")
    print(f"effectivity [{s['effectivity_min']:.3f}, {s['effectivity_max']:.3f}] median {s['effectivity_median']:.3f}  "
          f"pooled corr {s['pooled_loglog_corr']:.3f}  detrended "
          f"{format_corr(s['detrended_corr'])}")
    print(f"E {s['mean_E_initial']:.3e} -> {s['mean_E_final']:.3e}   D {s['mean_D_initial']:.3e} -> {s['mean_D_final']:.3e}   "
          f"M floor {s['mean_M_floor']:.3e} (share at K_max {s['mean_M_floor'] / s['mean_D_final']:.2f})")
    print(f"reference sensitivity on scoring paths: {worst:.2e} / {min_D:.2e} "
          f"= {worst / min_D:.2e}; direct max relative change {direct_max:.2e}, "
          f"triangle-bound violations {violations}")
    sc = scored[(precision["budget"], precision["train_seed"])]
    E32, E64, D32, D64 = sc["E_pi_plugin"], precision["E_pi_float64"], sc["D_pi"], precision["D_pi_float64"]
    print(f"precision (seed {precision['train_seed']}, K={precision['budget']}): E rel change "
          f"{abs(E64 - E32) / E32:.2e}, D rel change {abs(D64 - D32) / D32:.2e}")
    return out
