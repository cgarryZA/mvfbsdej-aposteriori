"""Reference validation for the state-nonlinear benchmark. It runs the reference solver on the analytic linear
family and compares it with its exact solution, builds references at successively finer resolutions along each
axis of the ladder and compares each level with the previous one, computes independent projection residuals of the
production reference, and compares the reported (production) resolution with a finer one. It also checks that a
saved validation record and the reference tables scored against agree.

The numerical construction is mvfbsdej.methods.tabulated_euler and the coefficient families are
mvfbsdej.state_nonlinear; the settings mapping, the reference configurations it resolves to and the result paths
belong to state_nonlinear.study, which passes them in.
"""
from dataclasses import asdict
import math
import numbers
import time

import numpy as np
from scipy.special import roots_legendre

from . import reference_io
from ..common import results_io
from mvfbsdej import state_nonlinear as SN
from mvfbsdej.methods import tabulated_euler as TE
from ..common.rowchecks import coverage_problems, squared_problems


ANALYTIC = ("max_dev_v", "max_dev_z", "max_dev_u", "max_abs_Y_minus_X", "max_abs_M")


def check_validation(val, settings):
    """Raise unless a validation record holds the five analytic diagnostics and exactly one projection row for each of
    the settings["N"] time steps, with every recorded maximum finite, nonnegative and within its limit."""
    bad = []

    def need(name, value, tol):
        if squared_problems({name: value}) or value > tol:
            bad.append(f"{name} = {value!r} (limit {tol:g})")

    proj, integ = settings["projection_tol"], settings["integration_change_tol"]
    for k in ANALYTIC:
        need(f"analytic_linear.{k}", val["analytic_linear"].get(k), settings["analytic_tol"])
    levels = val["projection_residuals"]["per_level"]
    steps = [lvl.get("i") for lvl in levels]
    bad += [f"projection step label {i!r} is not an integer" for i in steps
            if not isinstance(i, numbers.Integral) or isinstance(i, bool)]
    bad += [f"projection steps: {p}" for p in coverage_problems(steps, range(settings["N"]))]
    for lvl in levels:
        for k in ("r0", "rZ", "rU"):
            need(f"projection level {lvl.get('i')} {k}", lvl.get(k), proj)
        need(f"projection level {lvl.get('i')} integration_change", lvl.get("integration_change"), integ)
    if bad:
        raise ValueError("reference validation failed: " + "; ".join(bad))


def load_validation(path, settings):
    """The checked validation record at path."""
    val = results_io.read_json(path)
    check_validation(val, settings)
    return val


def check_reference_record(ref, rec, role):
    """Raise unless ref is the reference the validation record saved under role: config, coefficients and grid."""
    got = dict(config=asdict(ref.cfg), params=ref.p, N=ref.N, tau=ref.tau)
    diff = [k for k, v in got.items() if rec.get(k) != v]
    if diff:
        raise ValueError(f"the {role} reference differs from the validated one in {', '.join(diff)}")


def projection_residuals(ref, i, xs, panels=1500, nodes=8, tail_tol=1e-20, span=10.0):
    """Independent conditional-projection residuals at level i and off-grid states xs.

    E[.|x] is computed by a composite Gauss--Legendre rule on [-span, span] against the normal density, a quadrature
    independent of the Gauss--Hermite construction of the reference, with the Poisson terms cut off at the stricter
    tail_tol. Returns (r0, rZ, rU, integration_change), where the last is the largest change in the three
    conditional expectations when the panel count is halved.
    """
    p, tau, fam = ref.p, ref.tau, ref.family
    xs = np.asarray(xs, float)
    vi = ref.fields[i](xs)
    s = xs + tau * fam.b(vi)
    k, wk, _, _ = TE.poisson_terms(p["nu1"] * tau, tail_tol)
    nxt = ref.fields[i + 1]

    def integrate(n_panels):
        gl_x, gl_w = roots_legendre(nodes)
        edges = np.linspace(-span, span, n_panels + 1)
        mid = 0.5 * (edges[1:] + edges[:-1])
        half = 0.5 * (edges[1] - edges[0])
        xi = (mid[:, None] + half * gl_x[None, :]).ravel()
        # Gauss--Legendre weights scaled to each panel, repeated over the panels in the order of xi.
        panel_w = (half * gl_w[None, :] * np.ones((n_panels, 1))).ravel()
        w = panel_w * np.exp(-0.5 * xi ** 2) / math.sqrt(2 * math.pi)
        brownian_shift = p["sig0"] * math.sqrt(tau) * xi[None, :]
        E0 = np.zeros(len(xs))
        EZ = np.zeros(len(xs))
        EU = np.zeros(len(xs))
        for kk, wkk in zip(k, wk):
            jump_shift = p["h0"] * (kk - p["nu1"] * tau)
            points = s[:, None] + brownian_shift + jump_shift
            V = nxt(points)
            EV = (V * w[None]).sum(1)
            E0 += wkk * EV
            EZ += wkk * (V * w[None] * xi[None]).sum(1)
            EU += wkk * (kk - p["nu1"] * tau) * EV
        return E0, EZ / math.sqrt(tau), EU / (p["nu1"] * tau)
    E0, EZ, EU = integrate(panels)
    E0h, EZh, EUh = integrate(panels // 2)
    r0 = E0 - vi + tau * fam.f(xs)
    rZ = EZ - ref.zfields[i](xs)
    rU = EU - ref.ufields[i](xs)
    change = max(np.max(np.abs(E0 - E0h)), np.max(np.abs(EZ - EZh)), np.max(np.abs(EU - EUh)))
    return r0, rZ, rU, float(change)


def compare_fields(ref_a, ref_b, xs):
    """Sup differences of v, z, u between two references on the same time grid over the states xs, maximised over
    the levels; references on different time grids raise."""
    if ref_a.N != ref_b.N or abs(ref_a.tau - ref_b.tau) > 1e-12 * max(ref_a.tau, ref_b.tau):
        raise ValueError(f"references are on different time grids: N={ref_a.N}, tau={ref_a.tau!r} and "
                         f"N={ref_b.N}, tau={ref_b.tau!r}")
    xs = np.asarray(xs, float)
    dv = [float(np.max(np.abs(ref_a.fields[i](xs) - ref_b.fields[i](xs)))) for i in range(ref_a.N + 1)]
    dz = [float(np.max(np.abs(ref_a.zfields[i](xs) - ref_b.zfields[i](xs)))) for i in range(ref_a.N)]
    du = [float(np.max(np.abs(ref_a.ufields[i](xs) - ref_b.ufields[i](xs)))) for i in range(ref_a.N)]
    return dict(sup_v=max(dv), sup_z=max(dz), sup_u=max(du))


def get_reference(p, N, cfg, cache):
    """Build (or reuse within this call) the reference at cfg."""
    if cfg in cache:
        return cache[cfg]
    t0 = time.perf_counter()
    ref = TE.build_reference(p, N, p["T"] / N, cfg, family=SN.family(p))
    d = ref.diagnostics
    print(f"  built {asdict(cfg)} in {time.perf_counter() - t0:.0f}s: newton<= {d['max_newton_iterations']}, "
          f"|F|<= {d['max_abs_F']:.1e}, lip {d['max_lipschitz_estimate']:.4f}, "
          f"z-id {d['max_z_identity_dev']:.1e}, tail {d['max_tail_dev']:.1e}", flush=True)
    cache[cfg] = ref
    return ref


def analytic_linear_deviations(p, N, tau, cfg, xs, dW, dNc, x0):
    """The reference solver at cfg on the linear family b = -y, f = g = x of the parameters p, against that family's
    exact Euler solution Y = X, Z = sig0, U = h0, M = 0: the largest deviation of the fields v, z, u over the states
    xs and of the tuple simulated on (dW, dNc, x0)."""
    p_lin = dict(p, family="linear")
    lin = TE.build_reference(p_lin, N, tau, cfg, family=SN.family(p_lin))
    sim = lin.simulate(dW, dNc, x0)
    return dict(
        max_dev_v=max(float(np.max(np.abs(lin.fields[i](xs) - xs))) for i in range(N + 1)),
        max_dev_z=max(float(np.max(np.abs(lin.zfields[i](xs) - p_lin["sig0"]))) for i in range(N)),
        max_dev_u=max(float(np.max(np.abs(lin.ufields[i](xs) - p_lin["h0"]))) for i in range(N)),
        max_abs_Y_minus_X=float(np.max(np.abs(sim["Y"] - sim["X"]))),
        max_abs_M=float(np.max(np.abs(sim["M"]))))


def build_and_validate(settings, production, finer_cfg, ladder, ref_dir, target):
    """Build and validate the reference ladder {axis: [ReferenceConfig, ...]} with the production and finer_cfg
    ReferenceConfigs; save the reported and finer tables under the Path ref_dir and the validation record at the Path
    target."""
    N = settings["N"]
    p = dict(SN.DEFAULT)
    TAU = p["T"] / N
    xs = np.linspace(-8.0, 8.0, 3201) + 0.00123                 # off-grid comparison states
    probe = np.concatenate([np.linspace(-7.0, 7.0, 29) + 0.0071, [-11.9, -10.0, 10.0, 11.9]])
    dW, dNc, x0 = SN.draw_driving(p, N, TAU, settings["validation_paths"],
                                  np.random.default_rng(settings["validation_seed"]))
    cache, out = {}, dict(N=N, tau=TAU, production=asdict(production), finer=asdict(finer_cfg),
                          validation_seed=settings["validation_seed"], validation_paths=settings["validation_paths"])

    sims = {}

    def simulated(cfg):
        """The reference at cfg simulated on the validation paths, once per configuration."""
        if cfg not in sims:
            sims[cfg] = get_reference(p, N, cfg, cache).simulate(dW, dNc, x0)
        return sims[cfg]

    print("analytic linear family at the production level", flush=True)
    out["analytic_linear"] = analytic_linear_deviations(p, N, TAU, production, xs, dW, dNc, x0)
    print(f"  {out['analytic_linear']}", flush=True)

    print("reference ladder", flush=True)
    out["ladder"] = {}
    for axis, cfgs in ladder.items():
        refs = [get_reference(p, N, c, cache) for c in cfgs]
        rows, previous = [], None
        for k, (c, r) in enumerate(zip(cfgs, refs)):
            row = dict(config=asdict(c), build=dict((kk, vv) for kk, vv in r.diagnostics.items() if kk != "steps"))
            sim = simulated(c)
            if k > 0:
                row["fields_vs_previous"] = compare_fields(refs[k - 1], r, xs)
                row["coupled_D_pi_vs_previous"] = TE.coupled_dpi(previous, sim, N, TAU, p["nu1"])
                print(f"  {axis} level {k}: sup|dv| {row['fields_vs_previous']['sup_v']:.2e}  "
                      f"D_pi vs previous {row['coupled_D_pi_vs_previous']['D_pi']:.2e}", flush=True)
            rows.append(row)
            previous = sim
        out["ladder"][axis] = rows

    print("independent projection residuals at the production level", flush=True)
    prod = get_reference(p, N, production, cache)
    levels = []
    for i in range(N):
        r0, rZ, rU, ch = projection_residuals(prod, i, probe)
        levels.append(dict(i=i, r0=float(np.max(np.abs(r0))), rZ=float(np.max(np.abs(rZ))),
                           rU=float(np.max(np.abs(rU))), integration_change=ch))
    out["projection_residuals"] = dict(probe_states=probe.tolist(), per_level=levels)
    top = {k: max(l[k] for l in levels) for k in ("r0", "rZ", "rU", "integration_change")}
    print(f"  max r0 {top['r0']:.2e}  rZ {top['rZ']:.2e}  rU {top['rU']:.2e}  "
          f"(integration change {top['integration_change']:.1e})", flush=True)

    print("production level against the finer combined level", flush=True)
    finer = get_reference(p, N, finer_cfg, cache)
    out["production_vs_finer"] = dict(
        fields=compare_fields(prod, finer, xs),
        coupled=TE.coupled_dpi(simulated(production), simulated(finer_cfg), N, TAU, p["nu1"]))
    print(f"  sup|dv| {out['production_vs_finer']['fields']['sup_v']:.2e}  "
          f"D_pi {out['production_vs_finer']['coupled']['D_pi']:.2e}  "
          f"E|M_N|^2 {out['production_vs_finer']['coupled']['E_M_N_sq_a']:.3e}", flush=True)

    out["limits"] = dict(analytic=settings["analytic_tol"], projection=settings["projection_tol"],
                         integration_change=settings["integration_change_tol"])
    check_validation(out, settings)
    ref_dir.mkdir(parents=True, exist_ok=True)
    out["saved"] = {}
    for name, r in (("production", prod), ("finer", finer)):
        path = ref_dir / f"{name}.npz"
        out["saved"][name] = reference_io.save_reference(r, str(path))
        out["saved"][name].pop("diagnostics", None)
    results_io.write_json(str(target), out)
    print(f"wrote {target}", flush=True)
    return target
