"""The LSMC tuning sweep: Picard/LSMC configurations run on development seeds and judged by solver-internal
diagnostics. ``sweep`` writes one record per configuration under RESULT_DIR; ``selection`` chooses among them."""
import os

import numpy as np

from mvfbsdej.methods import lsmc
from ...common import results_io
from mvfbsdej.linear.model import DEFAULT as P, draw_driving
from mvfbsdej.methods.lsmc import Fields
from ..cohorts import FROZEN, LSMC_STEPS
from ...common.reporting import format_value as _fmt
from ...common.seeds import check_distinct, lsmc_dev_diagnostic_seed, lsmc_dev_regression_seed

# The directory of the sweep's records and of the selection made from them, beneath a results tree.
RESULT_DIR = "linear/lsmc/tuning"

N = LSMC_STEPS
TAU = P["T"] / N
DEV_SEEDS = list(range(100, 110))
N_TRAIN = FROZEN["n_train"]     # the production cloud size, so the sweep tunes the fit the cohort makes


def make_cloud(seed, n):
    dW, dNc, x0 = draw_driving(P, N, TAU, n, np.random.default_rng(seed))
    return dict(x0=x0, dW=dW, dNc=dNc)


def forward(fields, cloud, lam=1.0):
    """Interacting forward pass of cloud under fields with the feedback scaled by the continuation parameter lam."""
    return lsmc.forward(fields, P, TAU, cloud["x0"], cloud["dW"], cloud["dNc"], lam=lam)


def backward(X, m, cloud, basis, ridge):
    """Backward regression sweep on cloud A; returns raw fields, held-out regression MSE and the worst condition number.

    The states are standardised on all of cloud A; the first half is fitted and the second half is held out.
    """
    return lsmc.backward(X, m, P, TAU, cloud["dW"], cloud["dNc"], basis, ridge, n_fit=X.shape[0] // 2)


def fp_increment(f_old, f_new, Xdiag):
    """L2 norm of each field increment over nodes and diagnostic paths, divided by one plus the old field norm."""
    out = {}
    for name, ev in (("Y", "y"), ("Z", "z"), ("U", "u")):
        num = den = 0.0
        rng_i = range(N + 1) if name == "Y" else range(N)
        for i in rng_i:
            x = Xdiag[:, i]
            vo = getattr(f_old, ev)(i, x)
            vn = getattr(f_new, ev)(i, x)
            num += float(np.mean((vn - vo) ** 2))
            den += float(np.mean(vo ** 2))
        out[name] = float(np.sqrt(num) / (1.0 + np.sqrt(den)))
    return out


def run_config(cloudA, cloudB, basis, ridge, theta, iters, continuation=None):
    """One config trajectory on a seed's clouds; returns the per-iterate diagnostics record.

    Args:
        cloudA: the regression cloud; it is only read.
        cloudB: the diagnostic cloud; it is only read.
        continuation: (J, m_per_stage) or None.
    """
    f = Fields.zero(N)
    rec = []
    if continuation is None:
        schedule = [(1.0, iters)]
    else:
        J, mps = continuation
        schedule = [(j / J, mps) for j in range(1, J + 1)]
    k_total = 0
    for lam, m_iters in schedule:
        for _ in range(m_iters):
            XA, mA = forward(f, cloudA, lam=lam)
            fit, mse, cond = backward(XA, mA, cloudA, basis, ridge)
            if fit is None:
                k_total += 1
                rec.append(dict(k=k_total, lam=lam, mse=None, cond=None, max_abs=None,
                                incY=None, incZ=None, incU=None, finite=False))
                return rec
            f_new = f.mix(fit, theta)
            XB, _ = forward(f_new, cloudB, lam=lam)
            # An increment overflows as the iterates blow up; it is then undefined and recorded as null.
            inc = {k: (v if np.isfinite(v) else None) for k, v in fp_increment(f, f_new, XB).items()}
            k_total += 1
            # An exactly singular design has an unbounded condition number, recorded as null like an undefined value.
            cond = None if cond == float("inf") else cond
            row = dict(k=k_total, lam=lam, mse=mse, cond=cond, max_abs=f_new.max_abs(),
                       incY=inc["Y"], incZ=inc["Z"], incU=inc["U"],
                       finite=bool(np.isfinite(f_new.max_abs()) and np.isfinite(XB).all()))
            if not row["finite"]:
                # The diverged iterate: its undefined diagnostics are recorded as null.
                for key in ("mse", "cond", "max_abs"):
                    if row[key] is not None and not np.isfinite(row[key]):
                        row[key] = None
                rec.append(row)
                return rec
            rec.append(row)
            f = f_new
    return rec


# The stability screen of the development sweep. These four limits decided which configurations were eligible, and so
# which one was frozen for production (selection.select): changing any of them changes the experiment. They are
# screening limits chosen for this benchmark, whose fields are of order one, not derived bounds: every iterate
# finite and below MAX_ABS, the last Picard increments of Y, Z and U below INCREMENT_LIMITS, and a final held-out
# regression error within MSE_DRIFT of the best one along the iteration.
MAX_ABS = 1e3
INCREMENT_LIMITS = dict(incY=1e-3, incZ=1e-2, incU=1e-2)
MSE_DRIFT = 2.0


def stable(rec):
    """Check all four stability conditions for one development record."""
    if not rec or not all(r["finite"] for r in rec):
        return False
    if max(r["max_abs"] for r in rec) >= MAX_ABS:
        return False
    last = rec[-1]
    if any(last[k] is None for k in ("incY", "incZ", "incU")):
        return False
    if not all(last[k] < limit for k, limit in INCREMENT_LIMITS.items()):
        return False
    mses = [r["mse"] for r in rec]
    return mses[-1] <= MSE_DRIFT * min(mses)


def configurations():
    """The development grid: plain bases x ridges x damping, then continuation runs."""
    configs = []
    for basis in ("LIN", "QC"):
        for ridge in (0.0, 1e-6):
            for theta in (1.0, 0.75, 0.5, 0.25):
                configs.append(dict(basis=basis, ridge=ridge, theta=theta,
                                    continuation=None))
    for basis in ("LIN", "QC"):
        for theta in (1.0, 0.75, 0.5):
            configs.append(dict(basis=basis, ridge=0.0, theta=theta,
                                continuation=(5, 6)))
    return configs


def config_name(cfg):
    return (f"{cfg['basis']}_r{cfg['ridge']:g}_t{cfg['theta']:g}"
            + ("_cont" if cfg["continuation"] else ""))


def _over_seeds(reduce, values):
    """reduce(values) over the development seeds, or None when a seed's value is unavailable (null)."""
    return None if any(v is None for v in values) else float(reduce(values))


def check_streams(seeds):
    """Raise ValueError unless the development seeds are distinct and the regression cloud A and diagnostic cloud B of
    every seed are pairwise distinct streams."""
    seeds = list(seeds)
    repeated = sorted({s for s in seeds if seeds.count(s) > 1})
    if repeated:
        raise ValueError(f"linear.lsmc.tuning: development seeds {repeated} are requested more than once")
    labelled = [(f"{name} of development seed {s}", seed_of(s)) for s in seeds
                for name, seed_of in (("regression cloud A", lsmc_dev_regression_seed),
                                      ("diagnostic cloud B", lsmc_dev_diagnostic_seed))]
    check_distinct(labelled, "linear.lsmc.tuning")


def sweep(out_dir, iters=30, seeds=DEV_SEEDS, configs=None, n_train=N_TRAIN, n_diag=8192):
    """Run every configuration on every development seed and write <name>.json into out_dir.

    Each seed's regression cloud A (lsmc_dev_regression_seed, n_train paths) and diagnostic cloud B
    (lsmc_dev_diagnostic_seed, n_diag paths) are drawn once and shared by every configuration, so the
    configurations are compared on common clouds; the seeds must be distinct and their clouds disjoint streams
    (check_streams). The files are written after every seed has run, and each configuration's stability and final
    diagnostics are printed.
    """
    check_streams(seeds)
    os.makedirs(out_dir, exist_ok=True)
    configs = configs if configs is not None else configurations()
    records = [{} for _ in configs]
    for seed in seeds:
        cloudA = make_cloud(lsmc_dev_regression_seed(seed), n_train)
        cloudB = make_cloud(lsmc_dev_diagnostic_seed(seed), n_diag)
        for cfg, per_seed in zip(configs, records):
            per_seed[str(seed)] = run_config(cloudA, cloudB, cfg["basis"], cfg["ridge"], cfg["theta"],
                                        iters, cfg["continuation"])
        del cloudA, cloudB
    for cfg, per_seed in zip(configs, records):
        ok = all(stable(per_seed[str(s)]) for s in seeds)
        name = config_name(cfg)
        results_io.write_json(os.path.join(out_dir, f"{name}.json"),
                              dict(config=cfg, iters=iters, seeds=per_seed), indent=None)
        last = [per_seed[str(s)][-1] for s in seeds]
        lastY = _over_seeds(np.median, [r["incY"] for r in last])
        lastM = _over_seeds(np.median, [r["mse"] for r in last])
        maxC = _over_seeds(max, [r["max_abs"] for r in last])
        print(f"{name:22s} stable={str(ok):5s} med_incY={_fmt(lastY, '.2e')} "
              f"med_holdMSE={_fmt(lastM, '.2e')} max|coef|={_fmt(maxC, '.3g')}")
