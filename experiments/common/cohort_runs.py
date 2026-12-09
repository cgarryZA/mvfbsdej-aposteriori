"""Frozen-pilot split-sample cohorts: train_cohort writes a cohort's checkpoint files and their index
checkpoints.json, and score_cohort writes its scores.json. The calculation on supplied samples is
mvfbsdej.methods.split_sample; a cohort supplies the samples and the checkpoints and the Evaluation (its
``evaluation``) that scores them."""
import os
import time
from contextlib import contextmanager, nullcontext
from typing import Protocol

import torch

from mvfbsdej.methods.split_sample import Evaluation, ModelData, score_candidate

from . import results_io
from .rowchecks import (cell_key, check_squared, checkpoint_relpath, cohort_grid, coverage_problems,
                        parse_cell_key, score_row_problems)
from .seeds import check_distinct, pilot_seed, score_seed, training_batch_seed


class Cohort(Protocol):
    """The operations an adapter supplies to a cohort run: train_and_checkpoint trains for one seed and saves a
    checkpoint at each budget, load_net builds a candidate from a checkpoint payload, and make_model_batch and
    make_batch draw the driving samples (make_batch with the exact reference). Scoring a loaded candidate is its
    ``evaluation``, an Evaluation whose pilot_stats is None for a model without law dependence; with true_D_parts,
    its scored rows carry the components after D_pi."""
    name: str
    N: int
    evaluation: Evaluation
    def train_and_checkpoint(self, seed: int, budgets: list, ckpt_dir: str, device: str) -> dict: ...
    def load_net(self, ck: dict, device: str): ...
    def make_model_batch(self, seed: int, n: int) -> ModelData: ...
    def make_batch(self, seed: int, n: int): ...


class SampledCohort:
    """The batches of a cohort from its two model-specific methods: _driving(seed, n), the driving inputs
    (dW, dNc, x0) drawn from seed, and build_reference(dW, dNc, x0), the exact tuple on them. Needs N, tau and p."""

    def make_model_batch(self, seed, n):
        """ModelData only: the driving inputs (dW, dNc, x0) of seed, as drawn by make_batch, in float32."""
        return ModelData.in_float32(*self._driving(seed, n), self.N, self.tau, self.p)

    def make_batch(self, seed, n):
        """ModelData and the exact reference built from the same driving inputs."""
        dW, dNc, x0 = self._driving(seed, n)
        md = ModelData.in_float32(dW, dNc, x0, self.N, self.tau, self.p)
        return md, self.build_reference(dW, dNc, x0)


@contextmanager
def _threads(count):
    """Run torch on count CPU threads, restoring the caller's thread count afterwards."""
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def host_threads(adapter):
    """The context in which an adapter is trained and scored: its cpu_threads CPU threads when it sets them, else
    the caller's. On the CPU the result of a reduction depends on how many threads share it, so a cohort whose CPU
    results are recorded for one thread sets cpu_threads = 1 to make them independent of the machine's core count."""
    count = getattr(adapter, "cpu_threads", None)
    return nullcontext() if count is None else _threads(count)


def is_cuda(device) -> bool:
    """Whether device ("cuda", "cuda:1", a torch.device, ...) is a CUDA device."""
    return torch.device(device).type == "cuda"


def fingerprint(device: str) -> dict:
    """Determinism fingerprint for a device, with cuda spellings normalised to an explicit index."""
    dev = torch.device(device)
    if is_cuda(dev):
        idx = dev.index if dev.index is not None else (
            torch.cuda.current_device() if torch.cuda.is_available() else 0)
        device_norm = f"cuda:{idx}"
        name = (torch.cuda.get_device_name(idx) if torch.cuda.is_available()
                else "cuda-unavailable")
    else:
        device_norm, name = dev.type, dev.type
    return dict(torch=torch.__version__, cuda=(torch.version.cuda or "cpu"),
                device=name, device_norm=device_norm,
                dtype="float32", disable_cublaslt=os.environ.get("DISABLE_CUBLASLT", "0"),
                tf32=bool(torch.backends.cuda.matmul.allow_tf32))


def scoring_devices(adapters, device):
    """{adapter name: normalised device} for a study that scores several cohorts: an adapter's scoring_device when it
    has one (LSMC is scored on the host), else the requested device, which the study's fingerprint describes."""
    return {a.name: fingerprint(getattr(a, "scoring_device", device))["device_norm"] for a in adapters}


def chunk_count(settings, total, chunk):
    """settings[total] // settings[chunk], after requiring both to be positive integers with the chunk size dividing the total."""
    t, c = settings[total], settings[chunk]
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (t, c)) or t % c:
        raise ValueError(f"{total}={t!r} must be a positive integer multiple of {chunk}={c!r}")
    return t // c


# The directory of each published cohort beneath a results tree.
COHORT_DIRS = {"validation": "linear/neural", "lsmc": "linear/lsmc", "lqinventory": "lqinventory",
               "nonlinear_mean_0": "nonlinear_mean/strength_0", "nonlinear_mean_1": "nonlinear_mean/strength_1",
               "state_nonlinear": "state_nonlinear"}


def cohort_path(results_dir, name: str) -> str:
    """<results_dir>/<COHORT_DIRS[name]>/, the directory of one cohort's checkpoints, index and scores."""
    return os.path.join(str(results_dir), *COHORT_DIRS[name].split("/"))


def scores_path(results_dir, name: str) -> str:
    """The scores.json of one cohort, in its directory cohort_path under results_dir."""
    return os.path.join(cohort_path(results_dir, name), "scores.json")


def checkpoint_path(results_dir, name, budget, seed):
    """The path of the checkpoint of (budget, seed) for the cohort name: checkpoint_relpath(budget, seed) beneath the
    cohort's directory cohort_path under results_dir."""
    return os.path.join(cohort_path(results_dir, name), *checkpoint_relpath(budget, seed).split("/"))


def _same_file(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _check_stream_roles(adapter, seeds, where):
    """Raise ValueError naming the shared seeds unless the random streams that adapter.stream_roles(seeds) labels, when
    it has that method, are distinct. Called before any path is drawn."""
    roles = getattr(adapter, "stream_roles", None)
    if roles is not None:
        check_distinct(roles(seeds), where)


def train_cohort(adapter: Cohort, seeds, budgets, results_dir, device):
    """Fit one model per seed through the adapter, which saves a checkpoint of the fitted model (a net or LSMC fields)
    at each requested budget to its checkpoint_path, and write checkpoints.json under results_dir, recording the adapter's training_settings() when it has them. Repeated seeds
    or budgets, and for a neural cohort a seed outside the device's range, raise before any training. An adapter with
    a training_device is trained there, whatever device the caller requests."""
    with host_threads(adapter):
        return _train_cohort(adapter, seeds, budgets, results_dir, getattr(adapter, "training_device", device))


def _train_cohort(adapter, seeds, budgets, results_dir, device):
    cohort_grid(seeds, budgets, f"{adapter.name} training request")
    seeds, budgets = [int(s) for s in seeds], [int(b) for b in budgets]
    if getattr(adapter, "training_loss", None) is not None:
        for s in seeds:  # the device's seed range, for every seed before the first checkpoint is replaced
            training_batch_seed(s, device)
    _check_stream_roles(adapter, seeds, f"{adapter.name} training request")
    d = cohort_path(results_dir, adapter.name)
    ckdir = os.path.join(d, "ckpt")
    os.makedirs(ckdir, exist_ok=True)
    index = {"_config": {"seeds": seeds, "budgets": budgets}, "cells": {}}
    if hasattr(adapter, "training_settings"):
        index["_config"]["training"] = adapter.training_settings()
    t0 = time.time()
    for k, seed in enumerate(seeds):
        print(f"[{time.strftime('%H:%M:%S')}] train {adapter.name} seed {seed} "
              f"({k + 1}/{len(seeds)}, {len(budgets)} budgets)...", flush=True)
        cells = adapter.train_and_checkpoint(seed, budgets, ckdir, device)
        print(f"[{time.strftime('%H:%M:%S')}] seed {seed} done "
              f"({time.time() - t0:.0f}s elapsed)", flush=True)
        got, want = {int(b) for b in cells}, set(budgets)
        if got != want:
            raise ValueError(
                f"{adapter.name} seed {seed}: adapter returned budgets {sorted(got)} but "
                f"{sorted(want)} were requested (missing {sorted(want - got)}, "
                f"extra {sorted(got - want)})")
        for budget, path in cells.items():
            if not _same_file(path, checkpoint_path(results_dir, adapter.name, int(budget), seed)):
                raise ValueError(f"{adapter.name} seed {seed}: budget {budget} was saved at {path}, not at "
                                 f"{checkpoint_path(results_dir, adapter.name, int(budget), seed)}")
            index["cells"][cell_key(int(budget), seed)] = {
                "path": checkpoint_relpath(int(budget), seed)}
    results_io.write_json(os.path.join(d, "checkpoints.json"), index)
    return index


# What a checkpoint payload holds besides the settings it was trained with: its weights and the identity of its cell.
_NOT_SETTINGS = ("state_dict", "fields", "budget", "train_seed", "cohort")


def checkpoint_settings(ck):
    """The training settings a checkpoint payload records about itself, such as the width and depth of a net or the
    cloud size and damping of an LSMC fit: every entry but its weights and the identity of its cell."""
    return {k: v for k, v in ck.items() if k not in _NOT_SETTINGS}


def _merged_settings(index, ck_settings, where):
    """The training settings of a cohort combined from the ``training`` entry of its checkpoint index, which may be
    absent, and a checkpoint payload. A setting that both record must agree, else ValueError."""
    recorded = dict(index.get("_config", {}).get("training") or {})
    clash = {k: (recorded[k], v) for k, v in ck_settings.items() if k in recorded and recorded[k] != v}
    if clash:
        raise ValueError(f"{where}: the checkpoint index and a checkpoint record different training settings "
                         f"(index, checkpoint): {clash}")
    return {**recorded, **ck_settings}


def recorded_training(results_dir, name):
    """The training settings recorded for the cohort name under the results tree results_dir, for a reader that must
    describe how the scored checkpoints were trained without assuming an adapter's defaults.

    The settings are those under ``training`` in the cohort's scores when present. Otherwise they are read from
    the checkpoint index and the first checkpoint of its first cell, beside the scores; FileNotFoundError names the
    index or the checkpoint when it is missing."""
    art = results_io.read_json(scores_path(results_dir, name))
    if "training" in art:
        return art["training"]
    index_path = os.path.join(cohort_path(results_dir, name), "checkpoints.json")
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"{scores_path(results_dir, name)} records no training settings and has no "
                                f"checkpoint index beside it at {index_path}")
    index = results_io.read_json(index_path)
    budget, seed = parse_cell_key(next(iter(index["cells"])))
    ck_path = checkpoint_path(results_dir, name, budget, seed)
    if not os.path.isfile(ck_path):
        raise FileNotFoundError(f"{scores_path(results_dir, name)} records no training settings and the checkpoint "
                                f"{ck_path} is missing")
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    return _merged_settings(index, checkpoint_settings(ck), index_path)


def read_cell(adapter, checkpoints_dir, *, budget, seed):
    """The checkpoint payload of the cell (budget, seed) of adapter's cohort inside the results tree checkpoints_dir.
    The file at checkpoint_path is loaded on the CPU with torch.load(weights_only=True); then its stored budget and
    train_seed, and its cohort name when it records one, are checked against the cell and the adapter, and
    ValueError reports a mismatch."""
    key = cell_key(budget, seed)
    ck_path = checkpoint_path(checkpoints_dir, adapter.name, budget, seed)
    if not os.path.isfile(ck_path):
        raise FileNotFoundError(f"checkpoint missing at {key}: {ck_path}")
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    for field, want in (("budget", budget), ("train_seed", seed)):
        got = ck.get(field)
        if not isinstance(got, int) or isinstance(got, bool) or got != int(want):
            raise ValueError(
                f"checkpoint metadata mismatch at {key}: {ck_path} stores "
                f"{field}={got!r} but the cell is labelled {want}")
    # Only a checkpoint that records its cohort is checked for it.
    if "cohort" in ck and ck["cohort"] != adapter.name:
        raise ValueError(f"checkpoint metadata mismatch at {key}: {ck_path} was trained for the cohort "
                         f"{ck['cohort']!r}, not {adapter.name!r}")
    return ck


def load_cell(adapter, checkpoints_dir, device, *, budget, seed):
    """The net of the cell (budget, seed) of adapter's cohort inside the results tree checkpoints_dir, built by the
    adapter from the checked payload of read_cell."""
    return adapter.load_net(read_cell(adapter, checkpoints_dir, budget=budget, seed=seed), device)


def load_seed(adapter, checkpoints_dir, device, seed, budgets, B_A):
    """(nets, pilots) of one training seed: the net of its checkpoint at each of budgets (load_cell) and the pilot
    statistics of each net, frozen from the production pilot batch A of the seed, pilot_seed(seed), of B_A paths. The
    batch is built once for the seed and released before returning."""
    nets = [load_cell(adapter, checkpoints_dir, device, budget=budget, seed=seed) for budget in budgets]
    md_A = adapter.make_model_batch(pilot_seed(seed), B_A)
    return nets, [adapter.evaluation.pilot_stats(net, md_A) for net in nets]


def _score_cell(adapter, net, md_pilot, md_score, exact, key, budget, seed, visit=None):
    """The scored row of one checkpoint: pilot statistics, candidate, E_pi and D_pi (with its components when the
    adapter has true_D_parts) against the seed's exact reference. visit, when given, is called without gradients as
    visit(row, net, md_score, exact, candidate) once the row is complete."""
    pilot = md_pilot is not None
    scored = score_candidate(adapter.evaluation, net, md_pilot, md_score, exact)
    ch, D, parts, cand = dict(scored.channels), scored.D_pi, scored.parts, scored.candidate
    E_val = ch.get("E_pi")
    check_squared({"E_pi": E_val, "D_pi": D, **parts}, f"{adapter.name} score at {key}")
    row = dict(budget=budget, train_seed=seed, pilot_seed=pilot_seed(seed), score_seed=score_seed(seed), D_pi=D,
               **parts, ckpt=checkpoint_relpath(budget, seed),
               frozen_stats_sup_discrepancy=scored.sup_abs, frozen_stats_rel_discrepancy=scored.sup_rel)
    if not pilot:
        for k in ("pilot_seed", "frozen_stats_sup_discrepancy", "frozen_stats_rel_discrepancy"):
            del row[k]
    row.update(ch)
    row.pop("E_pi", None)
    row["E_pi_plugin"] = E_val
    problems = score_row_problems(row, complete=False)
    if problems:
        raise ValueError(f"{adapter.name} score at {key}: " + "; ".join(problems))
    if visit is not None:
        with torch.no_grad():
            visit(row, net, md_score, exact, cand)
    return row


def scored_artifact(adapter: Cohort, index, B_A, B_B, checkpoints_dir, device, visit=None):
    """The scored artifact of every checkpoint of index, as _scored_artifact describes, within host_threads(adapter)."""
    with host_threads(adapter):
        return _scored_artifact(adapter, index, B_A, B_B, checkpoints_dir, device, visit)


def _scored_artifact(adapter: Cohort, index, B_A, B_B, checkpoints_dir, device, visit=None):
    """The scores of every checkpoint of index under the results tree checkpoints_dir, returned in memory and not
    written.

    B_A is None exactly when adapter.evaluation.pilot_stats is None: no pilot batch is built and the rows carry no pilot
    fields. The driving batches and the exact reference are built once per training seed and shared by that seed's
    checkpoints; the pilot statistics, candidate and scores are recomputed for every checkpoint. The rows are in the
    order of index, whereas visit, when given, is called on each scored cell as _score_cell describes, seed by seed
    with one seed's cells consecutive. An adapter with a scoring_device is scored there, and the fingerprint records
    that device.

    The artifact carries, under ``training``, the settings the scored checkpoints record for their training (the
    index's and each checkpoint's own, required to agree), so that a reader of the scores does not need the
    checkpoints to describe them."""
    device = getattr(adapter, "scoring_device", device)
    fp = fingerprint(device)
    if (B_A is None) != (adapter.evaluation.pilot_stats is None):
        raise ValueError(f"{adapter.name}: B_A={B_A!r} must be None exactly when the adapter has no pilot")
    t0 = time.time()
    cells = index["cells"]
    by_seed = {}
    for j, key in enumerate(cells):
        budget, seed = parse_cell_key(key)
        by_seed.setdefault(seed, []).append((j, key, budget))
    _check_stream_roles(adapter, list(by_seed), f"{adapter.name} scoring")
    rows = [None] * len(cells)
    done, training = 0, None
    for seed, group in by_seed.items():
        # The driving batches and the reference depend on the seed only, so those of one seed are kept at a time and
        # its checkpoints are scored together.
        md_pilot = None if B_A is None else adapter.make_model_batch(pilot_seed(seed), B_A)
        # One draw of the scoring inputs: the exact reference is built from them at full precision and the
        # candidate is rolled out on their float32 copy, so D_pi includes the candidate's rounding of its inputs.
        md_score, exact = adapter.make_batch(score_seed(seed), B_B)
        if not all(isinstance(md, ModelData) for md in (md_pilot, md_score) if md is not None):
            raise TypeError(f"{adapter.name}.make_model_batch and make_batch must return ModelData.")
        for j, key, budget in group:
            done += 1
            print(f"[{time.strftime('%H:%M:%S')}] score {adapter.name} budget={budget} seed={seed} "
                  f"({done}/{len(cells)}, {time.time() - t0:.0f}s elapsed)", flush=True)
            ck = read_cell(adapter, checkpoints_dir, budget=budget, seed=seed)
            settings = _merged_settings(index, checkpoint_settings(ck), f"{adapter.name} checkpoint {key}")
            if training is not None and settings != training:
                raise ValueError(f"{adapter.name} checkpoint {key} records the training settings {settings}, not "
                                 f"{training} of the cohort's other checkpoints")
            training = settings
            rows[j] = _score_cell(adapter, adapter.load_net(ck, device), md_pilot, md_score, exact, key, budget, seed,
                                  visit)
        del md_pilot, md_score, exact
    art = {"benchmark": adapter.name, **({} if B_A is None else {"B_A": int(B_A)}), "B_B": int(B_B),
           "N": int(adapter.N), "training": training or {}, "fingerprint": fp, "rows": rows}
    return art


def score_cohort(adapter: Cohort, index, B_A, B_B, checkpoints_dir, results_dir, device, check=None):
    """Score every checkpoint of index as scored_artifact does and write the artifact to the cohort's scores.json
    under results_dir; returns the artifact. check, when given, is called with the artifact before it is written
    and may add to it; when it raises, nothing is written and an existing artifact is left as it was."""
    art = scored_artifact(adapter, index, B_A, B_B, checkpoints_dir, device)
    if check is not None:
        check(art)
    path = scores_path(results_dir, adapter.name)
    results_io.write_json(path, art)
    return art


def read_index(adapter: Cohort, seeds, budgets, checkpoints_dir):
    """The checkpoints.json of one cohort under the results tree checkpoints_dir, required to record and cover exactly
    the requested (seed, budget) product."""
    path, index = _index_file(adapter, checkpoints_dir)
    _check_training(adapter, index, path)
    return _checked_index(index, path, adapter.name, seeds, budgets, checkpoints_dir)


def open_cohort(adapter, checkpoints_dir):
    """The checkpoint index of adapter's cohort under the results tree checkpoints_dir, for exactly the seeds and
    budgets it records, after the checks of read_index."""
    path, index = _index_file(adapter, checkpoints_dir)
    _check_training(adapter, index, path)
    cfg = _recorded_grid(index, path)
    return _checked_index(index, path, adapter.name, cfg["seeds"], cfg["budgets"], checkpoints_dir)


def _index_file(adapter, checkpoints_dir):
    """(path, parsed index) of adapter's cohort index under the results tree checkpoints_dir."""
    path = os.path.join(cohort_path(checkpoints_dir, adapter.name), "checkpoints.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no checkpoint index at {path}")
    return path, results_io.read_json(path)


def _check_training(adapter, index, path):
    """Raise ValueError when the index records training settings that are not those of adapter. An index written
    before the settings were recorded has none and is read as it is."""
    recorded = index.get("_config", {}).get("training")
    if recorded is not None and recorded != adapter.training_settings():
        raise ValueError(f"checkpoint index at {path} records the training settings {recorded}, "
                         f"not {adapter.training_settings()} of the {adapter.name} adapter reading it")


def _recorded_grid(index, path):
    cfg = index.get("_config", {})
    if "seeds" not in cfg or "budgets" not in cfg:
        raise ValueError(f"checkpoint index at {path} records no seeds and budgets")
    return cfg


def _checked_index(index, path, name, seeds, budgets, checkpoints_dir):
    """index, after checking that its recorded seeds and budgets, the requested ones and its cells are the same
    product of distinct seeds and budgets, that each cell records its checkpoint_relpath and that
    each checkpoint file exists."""
    want = cohort_grid(seeds, budgets, f"requested cohort {name}")
    cfg = _recorded_grid(index, path)
    recorded = cohort_grid(cfg["seeds"], cfg["budgets"], f"checkpoint index at {path}")
    if set(recorded) != set(want):
        raise ValueError(f"checkpoint index at {path} records seeds {cfg['seeds']} and budgets {cfg['budgets']}, "
                         f"not those of the requested cohort")
    cells = index.get("cells", {})
    problems = coverage_problems(list(cells), [cell_key(b, s) for b, s in want])
    if problems:
        raise ValueError(f"checkpoint index at {path} does not hold the cells of the requested cohort: "
                         + ", ".join(problems))
    for b, s in want:
        key, rel = cell_key(b, s), checkpoint_relpath(b, s)
        if cells[key] != {"path": rel}:
            raise ValueError(f"checkpoint index at {path} records {cells[key]!r} for cell {key}, "
                             f"not the path {rel!r}")
    for b, s in want:
        ck_path = checkpoint_path(checkpoints_dir, name, b, s)
        if not os.path.isfile(ck_path):
            raise FileNotFoundError(f"checkpoint missing at {cell_key(b, s)}: {ck_path}")
    return index
