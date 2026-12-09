"""Checks of saved score rows that need no Torch: the (budget, seed) grid of a cohort, exactly one row per expected
cell, finite nonnegative squared values and the effectivity band of a scored cohort."""
from collections import Counter
import math
import numbers

import numpy as np

from mvfbsdej.util import CHANNEL_SUM_ATOL, CHANNEL_SUM_RTOL

# The four estimator channels, which sum to E_pi_plugin.
CHANNEL_FIELDS = ("E_X0", "E_YT", "E_CX", "E_CY")
SCORE_FIELDS = ("E_pi_plugin", "D_pi", *CHANNEL_FIELDS)
# The five components of D_pi that a scored row may carry.
ERROR_FIELDS = ("D_X", "D_Y", "D_Z", "D_U", "D_M")


def _ordered(keys):
    """keys sorted, or sorted by their repr when they do not compare."""
    try:
        return sorted(keys)
    except TypeError:
        return sorted(keys, key=repr)


def _is_index(v):
    """Whether v is an integer of at least 0; a bool is not one."""
    return isinstance(v, numbers.Integral) and not isinstance(v, bool) and v >= 0


def check_checkpoint_ids(rows, where):
    """Raise ValueError naming the row and field unless the saved budget and train_seed of every row are nonnegative
    integers. Python compares False with 0 and 0.0 with 0, so a malformed identifier would otherwise match a cell."""
    for i, r in enumerate(rows):
        for field in ("budget", "train_seed"):
            if not _is_index(r.get(field)):
                raise ValueError(f"{where}: row {i} has {field}={r.get(field)!r}, not a nonnegative integer")


def cohort_grid(seeds, budgets, where):
    """The (budget, seed) cells of a cohort, after requiring seeds and budgets to be lists of distinct nonnegative
    integers; ValueError names the repeated or invalid values."""
    out = {}
    for label, values in (("seeds", seeds), ("budgets", budgets)):
        values = list(values)
        bad = [v for v in values if not _is_index(v)]
        if bad:
            raise ValueError(f"{where}: {label} {bad[:8]} are not nonnegative integers")
        repeated = sorted(int(v) for v, n in Counter(int(v) for v in values).items() if n > 1)
        if repeated:
            raise ValueError(f"{where}: repeated {label} {repeated}")
        out[label] = [int(v) for v in values]
    return [(b, s) for b in out["budgets"] for s in out["seeds"]]


def coverage_problems(keys, cells):
    """Descriptions of the duplicate, missing and unexpected entries of keys against the expected cells."""
    want = set(cells)
    duplicate = _ordered(k for k, n in Counter(keys).items() if n > 1)
    missing, extra = _ordered(want - set(keys)), _ordered(set(keys) - want)
    return [f"{label} {found[:8]}" for label, found in
            (("duplicate", duplicate), ("missing", missing), ("unexpected", extra)) if found]


def cell_rows(rows, key, cells, where):
    """{key(row): row} for rows, after requiring exactly one row for each of the expected cells."""
    keys = [key(r) for r in rows]
    problems = coverage_problems(keys, cells)
    if problems:
        raise ValueError(f"{where}: rows do not cover the expected cells once: " + ", ".join(problems))
    return dict(zip(keys, rows))


def squared_problems(values):
    """'name=value' for every entry of the mapping values that is not a finite nonnegative real number; zero is
    valid."""
    return [f"{k}={v!r}" for k, v in values.items()
            if not isinstance(v, numbers.Real) or isinstance(v, bool) or not math.isfinite(v) or v < 0]


def check_squared(values, where):
    """Raise ValueError naming where and the offending entries unless every value of the mapping values is a finite
    nonnegative real number."""
    bad = squared_problems(values)
    if bad:
        raise ValueError(f"{where}: {', '.join(bad)} not finite and nonnegative")


def effectivity(D, E, where):
    """The effectivity D / E of one cell's error D_pi and estimator E_pi. Raises ValueError naming where unless both
    are finite nonnegative numbers, E is positive and the quotient is finite; D = 0 gives a zero ratio and E = 0,
    including 0 / 0, has none."""
    check_squared({"Epi": E, "Dpi": D}, where)
    if E == 0:
        raise ValueError(f"{where}: Epi = 0 (Dpi = {D!r}), where the effectivity D/E is undefined")
    ratio = float(D) / float(E)
    if math.isinf(ratio):
        raise ValueError(f"{where}: the effectivity Dpi/Epi exceeds the finite floating-point range "
                         f"(Dpi={float(D)!r}, Epi={float(E)!r})")
    return ratio


def row_effectivity(row, *label):
    """The effectivity of one closed-form result row, whose error is row["Dpi"] and estimator row["Epi"]
    (``effectivity``). A ValueError names the row by its fields label, as "cell (N=20, mode=Z, eps=0.1)"."""
    where = "cell (" + ", ".join(f"{k}={row.get(k)}" for k in label) + ")"
    return effectivity(row.get("Dpi"), row.get("Epi"), where)


def rows_with_ratio(rows, *label):
    """The rows of closed-form results with a positive estimator Epi, in order. A row with Epi = 0 and Dpi = 0 has no
    ratio and is left out; a row with Epi = 0 < Dpi raises ValueError naming its fields label (``row_effectivity``)."""
    kept = []
    for r in rows:
        if r["Epi"] == 0 and r["Dpi"] == 0:
            continue
        if r["Epi"] == 0:
            row_effectivity(r, *label)
        kept.append(r)
    return kept


def cell_key(budget, seed):
    """<budget>_<seed>, the key of a cohort's (budget, seed) cell in its checkpoint index and in messages."""
    return f"{budget}_{seed}"


def parse_cell_key(key):
    """(budget, seed) of a cell_key."""
    budget, seed = map(int, key.split("_"))
    return budget, seed


def checkpoint_name(budget, seed):
    """<budget>_<seed>.pt, the file name of a cell's checkpoint in its cohort's ckpt/ directory."""
    return f"{cell_key(budget, seed)}.pt"


def checkpoint_relpath(budget, seed):
    """ckpt/<budget>_<seed>.pt, the recorded link to a cell's checkpoint, relative to its cohort's directory."""
    return f"ckpt/{checkpoint_name(budget, seed)}"


def check_split_artifact(art, budgets, seeds, B_A, B_B, where="artifact", *, benchmark):
    """Raise ValueError unless the scored artifact art records benchmark, was scored at (B_A, B_B) (B_A None: without
    a pilot), its rows pass check_split_rows and each row records the checkpoint of its own cell of benchmark. The
    recorded path is compared as a string; no checkpoint file is opened."""
    if art.get("benchmark") != benchmark:
        raise ValueError(f"{where}: records benchmark {art.get('benchmark')!r}, expected {benchmark!r}")
    if (art.get("B_A"), art.get("B_B")) != (B_A, B_B):
        raise ValueError(f"{where}: (B_A, B_B) = ({art.get('B_A')}, {art.get('B_B')}) != ({B_A}, {B_B})")
    check_split_rows(art["rows"], budgets, seeds, where)
    foreign = [cell_key(r["budget"], r["train_seed"]) for r in art["rows"]
               if r.get("ckpt") != checkpoint_relpath(r["budget"], r["train_seed"])]
    if foreign:
        raise ValueError(f"{where}: rows not scored on the {benchmark} checkpoint of their own cell "
                         f"(cells {foreign[:8]})")


def score_row_problems(r, *, complete=True):
    """Descriptions of what is wrong with the scores of one row: a score that is not a finite nonnegative real number,
    four estimator channels that do not sum to E_pi_plugin, and a row carrying any error component without all five
    finite, nonnegative and summing to D_pi. With complete=False only the score fields the row carries are checked,
    and the channel sum only when it carries all of them."""
    problems = []
    values = {k: r.get(k) for k in SCORE_FIELDS if complete or k in r}
    bad = squared_problems(values)
    if bad:
        problems.append(f"{', '.join(bad)} not finite and nonnegative")
    elif all(k in values for k in SCORE_FIELDS) and not np.isclose(
            sum(values[k] for k in CHANNEL_FIELDS), values["E_pi_plugin"],
            rtol=CHANNEL_SUM_RTOL, atol=CHANNEL_SUM_ATOL):
        problems.append("the estimator channels do not sum to E_pi_plugin")
    if any(k in r for k in ERROR_FIELDS):
        parts = {k: r.get(k) for k in ERROR_FIELDS}
        bad = squared_problems(parts)
        if bad:
            problems.append(f"{', '.join(bad)} not finite and nonnegative")
        elif not (squared_problems({"D_pi": values.get("D_pi")}) or np.isclose(
                sum(parts.values()), values["D_pi"], rtol=CHANNEL_SUM_RTOL, atol=CHANNEL_SUM_ATOL)):
            problems.append("the error components do not sum to D_pi")
    return problems


def check_split_rows(rows, budgets, seeds, where="rows"):
    """Raise ValueError naming the offending cells unless rows cover the budget/seed product once, with finite
    nonnegative scores whose four estimator channels sum to E_pi_plugin; a row carrying any error component carries
    all five, finite and nonnegative, summing to D_pi."""
    check_checkpoint_ids(rows, where)
    keys = [(r["budget"], r["train_seed"]) for r in rows]
    problems = [f"(budget, seed) cells: {p}" for p in coverage_problems(keys, cohort_grid(seeds, budgets, where))]
    for (b, s), r in zip(keys, rows):
        problems += [f"cell (budget {b}, seed {s}): {p}" for p in score_row_problems(r)]
    if problems:
        more = f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""
        raise ValueError(f"{where}: " + "; ".join(problems[:5]) + more)


def effectivity_band(rows, where):
    """(min, max) of D_pi / E_pi_plugin over every row of a checked cohort; D_pi = 0 gives a zero ratio and a row with
    E_pi_plugin = 0, which has no ratio, raises ValueError naming its cell."""
    zero = [(r["budget"], r["train_seed"]) for r in rows if r["E_pi_plugin"] == 0]
    if zero:
        raise ValueError(f"{where}: E_pi_plugin = 0 at (budget, seed) {zero[:8]}, "
                         f"where D_pi / E_pi_plugin is undefined")
    ratio = [r["D_pi"] / r["E_pi_plugin"] for r in rows]
    return float(min(ratio)), float(max(ratio))
