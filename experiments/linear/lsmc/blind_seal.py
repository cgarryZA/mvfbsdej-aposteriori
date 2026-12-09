"""The LSMC estimator is computed twice for the same checkpoints and the two passes are compared.

``seal`` first computes E_pi of the freshly trained checkpoints without any exact reference, which is not yet built,
and writes it to ``blind_epi.json`` in the LSMC cohort directory. Scoring later computes E_pi again beside the
reference-based D_pi, and the two E_pi passes are compared:

* A seal and the scores of the run that wrote it, and the archived pair in results/, agree exactly: ``compare``
  raises on any difference, and nothing is written.
* Scores recomputed from the archived checkpoints (a rescore) may be produced on another machine. They are required
  to hold the sealed cells at the sealed batch sizes; a difference in E_pi does not stop the rescore. The scores are
  written with the ``discrepancy`` between them and the seal recorded under ``blind_seal_discrepancy``: how many
  cells differ, and the largest absolute and relative difference with its cell and checkpoint. The archived seal is
  then not copied beside them, because they do not reproduce it, and a seal an earlier run left in the same
  directory is removed.

``verify`` applies the same rule to a results tree, for whoever reads the scores afterwards.
"""
import math
import os

from ...common import cohort_runs, results_io
from ...common.rowchecks import checkpoint_relpath
from ...common.seeds import pilot_seed, score_seed

DISCREPANCY = "blind_seal_discrepancy"


def _seal_path(results_dir):
    return os.path.join(cohort_runs.cohort_path(results_dir, "lsmc"), "blind_epi.json")


def load_seal(results_dir):
    """The seal blind_epi.json in the LSMC cohort directory under results_dir."""
    return results_io.read_json(_seal_path(results_dir))


def write_seal(seal, results_dir):
    """Write seal to blind_epi.json in the LSMC cohort directory under results_dir and return the path."""
    path = _seal_path(results_dir)
    results_io.write_json(path, seal, indent=1)
    return path


def remove_seal(results_dir):
    """Delete blind_epi.json from the LSMC cohort directory under results_dir, if there is one."""
    path = _seal_path(results_dir)
    if os.path.exists(path):
        os.remove(path)


def seal(settings, results_dir):
    """Score E_pi of every LSMC checkpoint under results_dir without the exact reference and write the seal there.

    Args:
        settings: the LSMC cohort settings (seeds, budgets, B_A, B_B).
    """
    from ..cohorts import LSMCCohort
    ad = LSMCCohort()
    ev = ad.evaluation
    budgets, B_A, B_B = list(settings["budgets"]), settings["B_A"], settings["B_B"]
    cohort_runs.read_index(ad, settings["seeds"], budgets, results_dir)     # raises unless the index covers the cells
    out = dict(B_A=B_A, B_B=B_B, budgets=budgets, rows=[])
    for seed in settings["seeds"]:
        md_pilot = ad.make_model_batch(pilot_seed(seed), B_A)
        md_score = ad.make_model_batch(score_seed(seed), B_B)
        for k in budgets:
            net = cohort_runs.load_cell(ad, results_dir, "cpu", budget=k, seed=seed)
            fs = ev.pilot_stats(net, md_pilot)
            cand = ev.rollout(net, md_score, fs)
            ch = ev.score_E(cand, fs, md_score)
            out["rows"].append(dict(train_seed=seed, budget=k, E_pi_plugin=ch["E_pi"]))
            print(f"seed {seed} K={k:3d}  E_pi={ch['E_pi']:.6e}", flush=True)
    path = write_seal(out, results_dir)
    print("sealed ->", path)


def _estimates(doc, label):
    """{(train_seed, budget): E_pi_plugin} of doc's rows, after requiring a nonempty set of unique cells, each with a
    finite number."""
    rows = doc.get("rows") or []
    if not rows:
        raise ValueError(f"{label} has no rows")
    out = {}
    for r in rows:
        key = (r.get("train_seed"), r.get("budget"))
        if key in out:
            raise ValueError(f"{label}: duplicate cell seed {key[0]} K={key[1]}")
        v = r.get("E_pi_plugin")
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{label}: cell seed {key[0]} K={key[1]} has no finite E_pi_plugin ({v!r})")
        out[key] = v
    return out


def _paired(seal, full):
    """(sealed, revealed) E_pi by (train_seed, budget), after requiring the revealed artifact full to be scored at the
    sealed batch sizes B_A and B_B on exactly the sealed cells."""
    sizes = [(k, seal.get(k), full.get(k)) for k in ("B_A", "B_B")]
    if any(a is None or a != b for _, a, b in sizes):
        raise ValueError("batch sizes differ between seal and reveal: "
                         + ", ".join(f"{k} sealed {a!r}, revealed {b!r}" for k, a, b in sizes))
    s, f = _estimates(seal, "seal"), _estimates(full, "revealed artifact")
    if set(s) != set(f):
        only_s, only_f = sorted(set(s) - set(f)), sorted(set(f) - set(s))
        raise ValueError(f"cell set mismatch: sealed-only {only_s}, revealed-only {only_f}")
    return s, f


def discrepancy(seal, full):
    """How the E_pi of the revealed artifact full differs from the seal, after the structural checks of compare:
    None when every value is exactly equal, else the number of cells and of differing cells, the largest absolute
    difference and the largest relative difference |revealed - sealed| / sealed, each with its cell and checkpoint."""
    s, f = _paired(seal, full)
    bad = [k for k in sorted(s) if s[k] != f[k]]
    if not bad:
        return None

    def cell(key, size):
        seed, budget = key
        return dict(train_seed=seed, budget=budget, ckpt=checkpoint_relpath(budget, seed), sealed=s[key],
                    revealed=f[key], difference=size)
    absolute = {k: abs(f[k] - s[k]) for k in bad}
    relative = {k: absolute[k] / abs(s[k]) if s[k] else math.inf for k in bad}
    worst_abs, worst_rel = max(bad, key=absolute.get), max(bad, key=relative.get)
    return dict(cells=len(s), differing=len(bad), largest_absolute=cell(worst_abs, absolute[worst_abs]),
                largest_relative=cell(worst_rel, relative[worst_rel]))


def describe(found):
    """One sentence stating a discrepancy: its extent, size and location."""
    a, r = found["largest_absolute"], found["largest_relative"]
    return (f"E_pi differs between seal and reveal in {found['differing']}/{found['cells']} cells: largest absolute "
            f"difference {a['difference']:.3e} at seed {a['train_seed']} K={a['budget']} ({a['ckpt']}: sealed "
            f"{a['sealed']!r}, revealed {a['revealed']!r}); largest relative difference {r['difference']:.3e} at "
            f"seed {r['train_seed']} K={r['budget']} ({r['ckpt']}: sealed {r['sealed']!r}, revealed "
            f"{r['revealed']!r})")


def compare(seal, full):
    """Raise ValueError unless the revealed artifact full was scored at the sealed batch sizes B_A and B_B and
    reproduces every sealed E_pi exactly; returns the cell count."""
    found = discrepancy(seal, full)
    if found is not None:
        raise ValueError(describe(found))
    cells = len(seal["rows"])
    print(f"blind seal reproduced: all {cells} E_pi values exactly equal")
    return cells


def verify(results_dir):
    """Check the LSMC scores under results_dir against the blind seal by the rule of this module: rescored scores
    that record their discrepancy from the archived seal are reported and accepted; any other scores must reproduce
    the seal beside them exactly. Returns the cell count."""
    full = results_io.read_json(cohort_runs.scores_path(results_dir, "lsmc"))
    found = full.get(DISCREPANCY)
    if found is None:
        return compare(load_seal(results_dir), full)
    if os.path.exists(_seal_path(results_dir)):
        raise ValueError(f"{results_dir}: the LSMC scores record a discrepancy from the archived blind seal, yet a "
                         f"seal is saved beside them as if they reproduced it")
    print(f"blind seal not reproduced by these rescored LSMC scores: {describe(found)}")
    return found["cells"]
