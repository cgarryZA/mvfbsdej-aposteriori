"""Compare a freshly produced results tree with the saved one: ``./run.sh --compare`` reads rerun/results/ against
results/, and ``python -m experiments.compare FRESH SAVED`` any two trees.

The exit status is 1 when any structural mismatch is reported and 0 otherwise. The structural mismatches are:

- a scored cohort whose benchmark, batch sizes, grid or (budget, seed) cells differ, or whose cells have a defect
  that compare_cohort lists as a problem;
- a result file present in one tree only (a saved file that a run does not write is not required, see NOT_REQUIRED);
- in any other JSON file, a key on one side only, lists of different length or unequal non-numeric values, counted
  once per file (the entries of RETIRED_ENTRIES and ADDED_ENTRIES are printed and not counted); the lists of
  KEYED_LISTS are matched by their checkpoint and not by position, and a checkpoint on one side only is reported;
- in an NPZ archive, different array names or shapes.

Entries that describe the run and not its result (RUN_ENTRIES) are ignored. Numerical differences are reported with
their largest absolute and relative size and location, and the two builds and devices a cohort records are printed
beside them; they do not change the exit status.
"""
import math
import re
import sys
from pathlib import Path

import numpy as np

from .common import results_io
from .common.cohort_runs import COHORT_DIRS
from .common.rowchecks import CHANNEL_FIELDS, ERROR_FIELDS, cell_key, checkpoint_relpath

# The fields every scored row carries, and the optional components of D_pi.
REQUIRED_FIELDS = ("E_pi_plugin", "D_pi", *CHANNEL_FIELDS)
SCORE_FIELDS = (*REQUIRED_FIELDS, *ERROR_FIELDS)
# The identity of a scored cohort, which must be the same on both sides.
IDENTITY = ("benchmark", "B_A", "B_B", "N")
# The sampling identity of a cell: its pilot and scoring seeds.
CELL_IDENTITY = ("pilot_seed", "score_seed")
# Saved files that a run reads or writes elsewhere and does not have to write: the checkpoint indexes, the LSMC blind
# seal (verified by the LSMC scorer, which writes it only when it is reproduced), the LSMC tuning sweep and the
# state-nonlinear reference tables (inputs of a rescore).
NOT_REQUIRED = ("checkpoints.json", "linear/lsmc/blind_epi.json", "linear/lsmc/tuning/", "state_nonlinear/reference/")
# The four simulated continuous-time comparisons, whose saved files predate the current writer.
CONTINUOUS_RUNS = tuple(f"linear/continuous/{name}.json" for name in ("main", "fine960", "fine1920", "fine3840"))
# Entries a fresh run does not write but a saved file holds, and entries a fresh run writes that older saved files
# lack: {file or file directory: keys}. They are printed and not counted.
# A list index in a key stands for any index: "[*]" matches "[3]".
# The saved inventory control study holds the constants C_goal and k_max of a bound the study does not evaluate and, in
# each frozen-pilot row, E_frozen_pilot_original_batch, which equals the row's E_artifact. The saved matched-channel
# studies hold the scalar benchmark's jump intensity params/nu1, which the mark benchmarks replace by Lambda.
RETIRED_ENTRIES = {"linear/discrete/": ("/smallness",), **{f: ("/gate_constants",) for f in CONTINUOUS_RUNS},
                   "lqinventory/control.json": ("/constants/C_goal", "/constants/k_max",
                                                "/frozen_pilot[*]/E_frozen_pilot_original_batch"),
                   "marks/matched_": ("/params/nu1",)}
# A retrained state-nonlinear study records the batch size its checkpoints were trained with; the saved checkpoint
# index does not, and a rescore of it writes no batch.
ADDED_ENTRIES = {f: ("/summary/Dc_pert_over_Epi_plus_R_max", "/summary/log_fit_excluded") for f in CONTINUOUS_RUNS}
ADDED_ENTRIES["state_nonlinear/study.json"] = ("/_config/batch",)
# Lists whose entries are distinct checkpoints ordered by a measurement: {file: {list path: identity fields}}.
KEYED_LISTS = {"lqinventory/control.json": {"/refinement": ("budget", "train_seed"),
                                           "/identity_recheck": ("budget", "train_seed")}}
# Entries that describe a run, not its result: timings, the build and device, and records a newer scorer adds.
RUN_ENTRIES = frozenset({"elapsed_s", "runtime", "wall_time_total_s", "build_seconds", "fingerprint",
                         "cohort_fingerprints", "scoring_devices", "training", "blind_seal_discrepancy", "verdict"})


class StructuralMismatch(ValueError):
    """The two sides are not the same experiment, so their numbers are not compared."""


def _relative(fresh, saved):
    """|fresh - saved| / |saved|; 0 when both are zero and inf when only saved is."""
    if fresh == saved:
        return 0.0
    return abs(fresh - saved) / abs(saved) if saved else math.inf


def _cells(art, where):
    """{(budget, train_seed): row} of a scored artifact, each cell once and linked to its own checkpoint."""
    out = {}
    for r in art.get("rows", []):
        key = (r.get("budget"), r.get("train_seed"))
        if key in out:
            raise StructuralMismatch(f"{where}: cell {key} is scored more than once")
        if r.get("ckpt") != checkpoint_relpath(*key):
            raise StructuralMismatch(f"{where}: cell {key} links the checkpoint {r.get('ckpt')!r}, not its own")
        out[key] = r
    return out


def _lacking(cells, field):
    """The cells of {cell: row} whose row does not carry field."""
    return [k for k in sorted(cells) if field not in cells[k]]


def compare_cohort(fresh, saved, where="cohort"):
    """The comparison of two scored artifacts of one cohort, fresh against saved.

    Raises StructuralMismatch at once when the two do not record the same benchmark, B_A, B_B and N or do not hold
    the same (budget, seed) cells. Defects within the cells do not raise: they are collected in "problems" while
    the other fields are still compared. They are a different pilot_seed or score_seed, an i_star that is not an
    integer of 0 to N - 1 or that only one side carries in a cell, a required field missing from a cell and a
    component carried by only some of the cells of a side.

    Returns {"cells": number of cells, "fields": {field: record}, "only_fresh": [...], "only_saved": [...],
    "i_star": record, "problems": [...]}. A record counts the cells that differ in a field and, when any do, holds
    the largest absolute and the largest relative difference, each with its cell, checkpoint and the two values.
    A field is compared in every cell where both sides carry it. A component carried by every cell of one side and
    by none of the other is listed in only_fresh or only_saved and not compared. The i_star record counts the cells
    where the two valid indices differ."""
    for k in IDENTITY:
        if fresh.get(k) != saved.get(k):
            raise StructuralMismatch(f"{where}: {k} is {fresh.get(k)!r} in the fresh scores and {saved.get(k)!r} in "
                                     f"the saved ones")
    f, s = _cells(fresh, f"{where} (fresh)"), _cells(saved, f"{where} (saved)")
    if set(f) != set(s):
        raise StructuralMismatch(f"{where}: (budget, seed) cells only in the fresh scores "
                                 f"{sorted(set(f) - set(s))[:8]}, only in the saved ones {sorted(set(s) - set(f))[:8]}")
    problems = []
    for key in CELL_IDENTITY:
        differing = [k for k in sorted(f) if f[k].get(key) != s[k].get(key)]
        if differing:
            k = differing[0]
            problems.append(f"{key} differs in {len(differing)} cells, first {cell_key(*k)}: fresh {f[k].get(key)!r}, "
                            f"saved {s[k].get(key)!r}")
    valid = lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v < fresh["N"]
    for side, cells in (("fresh", f), ("saved", s)):
        invalid = [k for k in sorted(cells) if "i_star" in cells[k] and not valid(cells[k]["i_star"])]
        if invalid:
            problems.append(f"i_star is not an integer of 0 to {fresh['N'] - 1} in {len(invalid)} cells of the {side} "
                            f"scores, first {cell_key(*invalid[0])}: {cells[invalid[0]]['i_star']!r}")
    one_sided = [k for k in sorted(f) if ("i_star" in f[k]) != ("i_star" in s[k])]
    if one_sided:
        problems.append(f"i_star is carried by only one side in {len(one_sided)} cells, first {cell_key(*one_sided[0])}")
    moved = [k for k in sorted(f) if "i_star" in f[k] and "i_star" in s[k] and valid(f[k]["i_star"])
             and valid(s[k]["i_star"]) and f[k]["i_star"] != s[k]["i_star"]]
    i_star = dict(differing=len(moved))
    if moved:
        i_star.update(budget=moved[0][0], train_seed=moved[0][1], fresh=f[moved[0]]["i_star"],
                      saved=s[moved[0]]["i_star"])
    only = dict(fresh=[], saved=[])
    fields = {}
    for field in SCORE_FIELDS:
        lacking = {"fresh": _lacking(f, field), "saved": _lacking(s, field)}
        for side, cells in (("fresh", f), ("saved", s)):
            if lacking[side] and (field in REQUIRED_FIELDS or len(lacking[side]) < len(cells)):
                problems.append(f"{field} is missing from {len(lacking[side])} cells of the {side} scores, first "
                                f"{cell_key(*lacking[side][0])}")
        for side, other in (("fresh", "saved"), ("saved", "fresh")):
            if field in ERROR_FIELDS and not lacking[side] and len(lacking[other]) == len(f):
                only[side].append(field)
        both = [k for k in sorted(f) if field in f[k] and field in s[k]]
        if not both:
            continue
        differing = [k for k in both if f[k][field] != s[k][field]]
        record = dict(differing=len(differing))
        for label, size in (("largest_absolute", lambda k: abs(f[k][field] - s[k][field])),
                            ("largest_relative", lambda k: _relative(f[k][field], s[k][field]))):
            if differing:
                worst = max(differing, key=size)
                record[label] = dict(budget=worst[0], train_seed=worst[1], ckpt=checkpoint_relpath(*worst),
                                     fresh=f[worst][field], saved=s[worst][field], difference=size(worst))
        fields[field] = record
    return dict(cells=len(f), fields=fields, only_fresh=sorted(only["fresh"]), only_saved=sorted(only["saved"]), i_star=i_star,
                problems=problems)


def compare_npz(fresh, saved):
    """The differences between two NPZ archives, fresh against saved, as (numeric, other).

    other lists the structural ones: an array on one side only, different shapes or a non-numeric array that is not
    equal. numeric is a list of (name, differing entries, largest absolute, largest relative difference) for each
    array of the same shape whose values differ."""
    numeric, other = [], []
    with np.load(fresh, allow_pickle=False) as a, np.load(saved, allow_pickle=False) as b:
        for name in sorted(set(a.files) | set(b.files)):
            if name not in a.files or name not in b.files:
                other.append(f"{name}: only in the {'fresh' if name in a.files else 'saved'} file")
                continue
            x, y = a[name], b[name]
            if x.shape != y.shape:
                other.append(f"{name}: shape {x.shape} in the fresh file, {y.shape} in the saved one")
            elif x.dtype.kind not in "biuf" or y.dtype.kind not in "biuf":
                if not np.array_equal(x, y):
                    other.append(f"{name}: unequal non-numeric values")
            elif not np.array_equal(x, y, equal_nan=True):
                x, y = x.astype(float), y.astype(float)
                diff = np.abs(x - y)
                ratio = np.where(x == y, 0.0, np.abs(x - y) / np.where(y == 0, np.nan, np.abs(y)))
                numeric.append((name, int(np.count_nonzero(~((x == y) | (np.isnan(x) & np.isnan(y))))),
                                float(np.nanmax(diff)), float(np.nanmax(np.where(np.isnan(ratio), np.inf, ratio)))))
    return numeric, other


def _keyed(entries, fields):
    """{identity: entry} of a list of dicts that each carry fields, or None when an entry lacks one or two entries
    share an identity."""
    out = {}
    for e in entries:
        if not isinstance(e, dict) or any(f not in e for f in fields):
            return None
        key = tuple(e[f] for f in fields)
        if key in out:
            return None
        out[key] = e
    return out


def _entry_key(line):
    """(key with every list index replaced by [*], side) of an "only in the ... file" line, or None for another line."""
    head, sep, tail = line.partition(": only in the ")
    return (re.sub(r"\[[^\]]*\]", "[*]", head), tail) if sep else None


def compare_values(fresh, saved, path="", keyed=None):
    """The differences between two parsed result documents, walked together in stored order.

    Returns (numeric, other): numeric is a list of (path, fresh, saved) for every number that differs, and other a
    list of descriptions of everything else that differs, such as a key on one side only, lists of different length
    or unequal strings. Entries named in RUN_ENTRIES are skipped. keyed maps the path of a list to the fields that
    identify its entries: such a list is matched by identity, entries of a common identity are compared under a path
    that names it, and an identity on one side only is reported."""
    numeric, other = [], []
    is_number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if isinstance(fresh, dict) and isinstance(saved, dict):
        for k in sorted(set(fresh) | set(saved), key=str):
            if k in RUN_ENTRIES:
                continue
            if k not in fresh or k not in saved:
                other.append(f"{path}/{k}: only in the {'fresh' if k in fresh else 'saved'} file")
                continue
            n, o = compare_values(fresh[k], saved[k], f"{path}/{k}", keyed)
            numeric += n
            other += o
    elif isinstance(fresh, list) and isinstance(saved, list):
        fields = (keyed or {}).get(path)
        by_fresh, by_saved = (_keyed(fresh, fields), _keyed(saved, fields)) if fields else (None, None)
        if by_fresh is not None and by_saved is not None:
            for key in sorted(set(by_fresh) | set(by_saved)):
                name = f"{path}[{', '.join(f'{f}={v}' for f, v in zip(fields, key))}]"
                if key not in by_fresh or key not in by_saved:
                    other.append(f"{name}: only in the {'fresh' if key in by_fresh else 'saved'} file")
                    continue
                n, o = compare_values(by_fresh[key], by_saved[key], name, keyed)
                numeric += n
                other += o
            return numeric, other
        if len(fresh) != len(saved):
            other.append(f"{path}: {len(fresh)} entries in the fresh file, {len(saved)} in the saved one")
        for i, (a, b) in enumerate(zip(fresh, saved)):
            n, o = compare_values(a, b, f"{path}[{i}]", keyed)
            numeric += n
            other += o
    elif is_number(fresh) and is_number(saved):
        if fresh != saved:
            numeric.append((path, fresh, saved))
    elif fresh != saved:
        other.append(f"{path}: {fresh!r} in the fresh file, {saved!r} in the saved one")
    return numeric, other


def _describe(record, field):
    if not record["differing"]:
        return f"    {field:<12} identical"
    a, r = record["largest_absolute"], record["largest_relative"]
    cell = lambda w: f"{cell_key(w['budget'], w['train_seed'])} ({w['ckpt']}: fresh {w['fresh']!r}, saved {w['saved']!r})"
    return (f"    {field:<12} differs in {record['differing']} cells\n"
            f"        largest absolute {a['difference']:.3e} at {cell(a)}\n"
            f"        largest relative {r['difference']:.3e} at {cell(r)}")


def _build(art):
    fp = art.get("fingerprint") or {}
    return f"torch {fp.get('torch', '?')} on {fp.get('device_norm', fp.get('device', '?'))}"


def _expected(saved_dir):
    """The saved result files (JSON and NPZ) that a fresh tree must also hold, relative to saved_dir."""
    return {p.relative_to(saved_dir).as_posix() for kind in ("*.json", "*.npz") for p in saved_dir.rglob(kind)
            if not any(p.relative_to(saved_dir).as_posix().startswith(n) or p.name == n for n in NOT_REQUIRED)}


def _print_other(other, out):
    for line in other[:8]:
        out(f"    {line}")
    if len(other) > 8:
        out(f"    ... and {len(other) - 8} more")


def compare_trees(fresh_dir, saved_dir, out=print):
    """Compare every result file under fresh_dir with its counterpart under saved_dir and report through out.
    Returns the number of structural mismatches: a fresh file with no saved counterpart, an expected saved file
    with no fresh counterpart, a cohort or a file that differs structurally each count one."""
    fresh_dir, saved_dir = Path(fresh_dir), Path(saved_dir)
    cohorts = {f"{d}/scores.json": name for name, d in COHORT_DIRS.items()}
    present = {p.relative_to(fresh_dir).as_posix() for kind in ("*.json", "*.npz") for p in fresh_dir.rglob(kind)
               if p.name != "checkpoints.json"}
    if not present:
        raise FileNotFoundError(f"no result files under {fresh_dir}; run ./run.sh --rescore or --retrain first")
    files = sorted(present | _expected(saved_dir))
    mismatches = 0
    out(f"comparing {fresh_dir} (fresh) with {saved_dir} (saved)")
    for rel in files:
        if rel not in present:
            out(f"\n{rel}\n    STRUCTURAL MISMATCH: no fresh counterpart")
            mismatches += 1
            continue
        if not (saved_dir / rel).is_file():
            out(f"\n{rel}\n    STRUCTURAL MISMATCH: no saved counterpart")
            mismatches += 1
            continue
        if (fresh_dir / rel).read_bytes() == (saved_dir / rel).read_bytes():
            out(f"\n{rel}\n    the same file byte for byte")
            continue
        if rel.endswith(".npz"):
            out(f"\n{rel}")
            numeric, other = compare_npz(fresh_dir / rel, saved_dir / rel)
            _print_other(other, out)
            mismatches += bool(other)
            for name, count, absolute, relative in numeric:
                out(f"    {name}: {count} entries differ, largest absolute {absolute:.3e}, largest relative "
                    f"{relative:.3e}")
            if not numeric and not other:
                out("    every array is equal")
            continue
        fresh, saved = results_io.read_json(fresh_dir / rel), results_io.read_json(saved_dir / rel)
        if rel in cohorts:
            out(f"\n{rel}  [{cohorts[rel]}: fresh {_build(fresh)}, saved {_build(saved)}]")
            try:
                found = compare_cohort(fresh, saved, rel)
            except StructuralMismatch as exc:
                out(f"    STRUCTURAL MISMATCH: {exc}")
                mismatches += 1
                continue
            out(f"    {found['cells']} matching checkpoint IDs")
            for problem in found["problems"]:
                out(f"    STRUCTURAL MISMATCH: {problem}")
            mismatches += bool(found["problems"])
            for field, record in found["fields"].items():
                out(_describe(record, field))
            if found["i_star"]["differing"]:
                w = found["i_star"]
                out(f"    i_star       differs in {w['differing']} cells, first {cell_key(w['budget'], w['train_seed'])}: "
                    f"fresh {w['fresh']!r}, saved {w['saved']!r}")
            for side in ("fresh", "saved"):
                if found[f"only_{side}"]:
                    out(f"    only the {side} scores carry {', '.join(found[f'only_{side}'])}")
            continue
        out(f"\n{rel}")
        numeric, other = compare_values(fresh, saved, keyed=KEYED_LISTS.get(rel))
        known = {(key, f"{side} file") for table, side in ((RETIRED_ENTRIES, "saved"), (ADDED_ENTRIES, "fresh"))
                 for d, keys in table.items() if rel.startswith(d) for key in keys}
        retired = [line for line in other if _entry_key(line) in known]
        other = [line for line in other if _entry_key(line) not in known]
        _print_other(other, out)
        for line in retired:
            out(f"    {line} (known archive difference)")
        mismatches += bool(other)
        if numeric:
            abs_path, a, b = max(numeric, key=lambda t: abs(t[1] - t[2]))
            rel_path, c, d = max(numeric, key=lambda t: _relative(t[1], t[2]))
            out(f"    {len(numeric)} numbers differ\n"
                f"        largest absolute {abs(a - b):.3e} at {abs_path} (fresh {a!r}, saved {b!r})\n"
                f"        largest relative {_relative(c, d):.3e} at {rel_path} (fresh {c!r}, saved {d!r})")
        elif not other and not retired:
            out("    every compared value is equal")
    out(f"\n{len(files)} result files checked; {mismatches} structural mismatches")
    return mismatches


def main(argv):
    if len(argv) != 2:
        print("usage: python -m experiments.compare FRESH_RESULTS SAVED_RESULTS", file=sys.stderr)
        return 2
    try:
        return 1 if compare_trees(*argv) else 0
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
