"""Run the paper's numerical studies.

Settings come from each study's PAPER mapping. Each mode writes into a new staging directory, which replaces its
output directory when the mode succeeds: rerun/ for rescore and retrain, rerun-lsmc-selection/ for the LSMC
selection check, so that a short check never deletes the output of a long retrain. When a mode fails or is
interrupted its staging directory is kept with what it had written and its path is printed. The compare mode writes
nothing: it reports how rerun/results/ differs from results/ (experiments.compare).
"""
import importlib
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
RERUN = ROOT / "rerun"
SELECTION_CHECK = ROOT / "rerun-lsmc-selection"


STEPS = ("compute", "train", "score")

# The paper's studies, as module names within the experiments package, in the order they run. A study provides the
# steps its module defines: compute(settings, results_dir) for a closed-form computation, train(settings,
# results_dir, device) for the checkpoints of its networks and score(settings, results_dir, checkpoints_dir, device)
# for results derived from checkpoints; settings is the module's PAPER.
#
# The order matters after the three cohort studies: candidate_stats_effectivity scores the checkpoints of
# split_sample_cohorts and nonlinear_mean, checkpoint_selection and heldout_objective those of split_sample_cohorts,
# and lqinventory.control the inventory checkpoints and the inventory scores split_sample_cohorts writes.
STUDIES = (
    "linear.discrete",
    "linear.continuous.simulated",
    "linear.continuous.exact",
    "fulllaw",
    "sine",
    "marks.continuous",
    "marks.cutoff",
    "vector",
    "marks.nig",
    "marks.matched_channels",
    "linear.continuous.refinement",
    "linear.monotonicity",
    "split_sample_cohorts",
    "nonlinear_mean",
    "state_nonlinear.study",
    "solver_comparisons.candidate_stats_effectivity",
    "solver_comparisons.checkpoint_selection",
    "solver_comparisons.heldout_objective",
    "lqinventory.control",
)


def device():
    """The torch device every neural step uses: CUDA when available, else the CPU."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _selected(studies):
    if studies is None:
        return list(STUDIES)
    unknown = sorted(set(studies) - set(STUDIES))
    if unknown:
        raise ValueError(f"unknown studies {unknown}")
    return [name for name in STUDIES if name in studies]


def _module(name):
    return importlib.import_module(f"{__package__}.{name}")


def _check_settings(settings):
    """Raise ValueError unless every key of settings names a study of STUDIES."""
    unknown = sorted(set(settings or ()) - set(STUDIES))
    if unknown:
        raise ValueError(f"unknown settings {unknown}; the studies are {list(STUDIES)}")


def _settings(name, settings):
    """The settings of one study: settings[name] when given, else the module's PAPER."""
    if settings and name in settings:
        return settings[name]
    return getattr(_module(name), "PAPER", None)


def _step(name, step, *args):
    print(f"== {step} {name} ==", flush=True)
    t0 = time.perf_counter()
    getattr(_module(name), step)(*args)
    print(f"   {step} {name}: {time.perf_counter() - t0:.1f}s", flush=True)


def closed_form_results(name):
    """The result files that a rescore copies from the saved results, relative to a results directory: the RESULTS
    (several files) or RESULT (one file) that the module of the study declares, when the module has a compute step
    and no train step. Such a study, whether a closed-form calculation or a simulation, is recomputed only by a
    retrain. A study with a train step returns none: what its compute writes is an input of its own scoring."""
    module = _module(name)
    if not hasattr(module, "compute") or hasattr(module, "train"):
        return ()
    return tuple(module.RESULTS) if hasattr(module, "RESULTS") else (module.RESULT,)


def copy_saved_results(results_dir, saved=RESULTS, studies=None):
    """Copy the saved results of the closed-form studies from saved into results_dir, so that results_dir holds every
    result a rescore does not recompute. Inputs that a scoring step reads from the saved tree, such as the
    state-nonlinear reference tables, are not copied: the rescored results are derived from them, not replacements
    for them."""
    for name in _selected(studies):
        for rel in closed_form_results(name):
            src, dst = Path(saved) / rel, Path(results_dir) / rel
            if not src.is_file():
                raise FileNotFoundError(f"missing saved result: {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)


def _run_steps(steps, results_dir, checkpoints_dir, settings, dev, studies):
    """Run the named steps of each selected study, in the order of STUDIES and of STEPS within a study, writing into
    results_dir; score steps read their checkpoints from the results tree checkpoints_dir."""
    for name in _selected(studies):
        module, s = _module(name), _settings(name, settings)
        for step in steps:
            if hasattr(module, step):
                args = {"compute": (), "train": (dev,), "score": (str(checkpoints_dir), dev)}[step]
                _step(name, step, s, str(results_dir), *args)


def rescore_results(results_dir, *, settings=None, dev=None, studies=None, saved=RESULTS):
    """Score the saved checkpoints under the results tree saved into results_dir, after copying the saved
    closed-form results there. Trains nothing and runs no closed-form computation.

    Args:
        settings: optional {study name: settings}; a study not named uses its PAPER.
        dev: torch device; default device().
        studies: optional subset of STUDIES; default every study.
        saved: the results tree holding the checkpoints and the closed-form results; default results/.
    """
    _check_settings(settings)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    copy_saved_results(results_dir, saved, studies)
    _run_steps(("score",), results_dir, saved, settings, dev or device(), studies)
    return results_dir


def retrain_results(results_dir, *, settings=None, dev=None, studies=None):
    """Recompute every closed-form study, train every network from scratch and score the new checkpoints, all
    inside results_dir; nothing outside it is read except the release inputs the studies name themselves.
    settings, dev and studies are those of rescore_results."""
    _check_settings(settings)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    _run_steps(STEPS, results_dir, results_dir, settings, dev or device(), studies)
    return results_dir


def replace_dir(staging, dest):
    """Install the directory staging as dest and return dest. An existing dest is first renamed to
    ``<staging name>-old`` beside staging and deleted once staging has been renamed to dest. If the installation
    fails with OSError, or is interrupted, the old directory is renamed back to dest when dest is vacant, and OSError
    is raised for a failure. If renaming it back fails too, the previous output stays in the ``-old`` directory and
    the error names it."""
    staging, dest = Path(staging), Path(dest)
    old = staging.with_name(f"{staging.name}-old") if dest.exists() else None
    try:
        if old is not None:
            os.rename(dest, old)
        os.rename(staging, dest)
    except OSError as exc:
        if old is not None and old.exists() and not dest.exists():
            try:
                os.rename(old, dest)
            except OSError:
                raise OSError(f"could not rename {staging} to {dest}, and the previous output remains in "
                              f"{old}") from exc
        raise OSError(f"could not rename {staging} to {dest}") from exc
    except BaseException:
        if old is not None and old.exists() and not dest.exists():
            os.rename(old, dest)
        raise
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)
        if old.exists():
            print(f"warning: could not delete the previous output in {old}; delete it by hand", file=sys.stderr)
    return dest


def in_rerun(mode, work, dest=None):
    """Run work(staging) in a new staging directory beside dest (default rerun/); on success the staging directory
    replaces dest. When work raises, or is interrupted, the staging directory is kept with whatever work wrote there,
    its path is printed and the original exception propagates; dest keeps the last successful output. Returns dest."""
    dest = RERUN if dest is None else Path(dest)
    staging = dest.with_name(f".{dest.name}-{os.getpid()}-{time.time_ns()}")
    staging.mkdir()
    print(f"{mode}: writing to {staging}, which replaces {dest} on success", flush=True)
    try:
        work(staging)
    except BaseException:
        print(f"{mode}: failed; the partial output is kept in {staging} and {dest} is unchanged", file=sys.stderr,
              flush=True)
        raise
    try:
        return replace_dir(staging, dest)
    except OSError as exc:
        raise RuntimeError(f"could not replace {dest} ({exc}); the output of this run is in {staging}") from exc


def _run(mode, results_step):
    """Into rerun/results/: the paper-size results of results_step. Returns that directory."""
    def work(run_dir):
        dev = device()
        print(f"{mode}: device {dev}", flush=True)
        results_step(run_dir / "results", dev=dev)
    return in_rerun(mode, work) / "results"


def rescore():
    """Score the saved checkpoints afresh into rerun/results/, beside a copy of the saved closed-form results."""
    return _run("rescore", rescore_results)


def retrain():
    """Recompute every experiment and train and score every network into rerun/results/."""
    return _run("retrain", retrain_results)


def check_lsmc_selection():
    """Rerun the LSMC tuning sweep on the development seeds into rerun-lsmc-selection/results/linear/lsmc/tuning/,
    repeat the configuration selection over it into selected_config.json in the same place, and print the selected
    configuration beside the frozen production one, linear.cohorts.FROZEN, with each setting in which they differ.
    Reads no saved result and writes nothing outside rerun-lsmc-selection/, so rerun/ is left as it was. Returns
    rerun-lsmc-selection/ whether or not the two configurations agree."""
    import numpy as np
    from .linear.lsmc import selection, tuning
    from .linear.cohorts import FROZEN

    def work(run_dir):
        dev_dir = run_dir / "results" / tuning.RESULT_DIR
        # The diverging configurations overflow; their iterates are recorded as null.
        with np.errstate(all="ignore"):
            tuning.sweep(str(dev_dir))
        sel = selection.select(dev_dir, dev_dir / "selected_config.json")
        frozen = {k: FROZEN[k] for k in ("basis", "ridge", "theta", "continuation")}
        selected = {k: sel[k] for k in frozen}
        print(f"selected                 : {selected}")
        print(f"frozen production        : {frozen}")
        differing = [k for k in frozen if selected[k] != frozen[k]]
        if differing:
            print("the selection differs from the frozen production configuration:")
            for k in differing:
                print(f"  {k}: frozen {frozen[k]!r}, selected {selected[k]!r}")
        else:
            print("the selection equals the frozen production configuration")
    return in_rerun("check-lsmc-selection", work, SELECTION_CHECK)


MODES = {"rescore": rescore, "retrain": retrain, "check-lsmc-selection": check_lsmc_selection}


def main(argv):
    if len(argv) != 1 or argv[0] not in (*MODES, "compare"):
        print(f"usage: python -m experiments.runner {{{'|'.join((*MODES, 'compare'))}}}", file=sys.stderr)
        return 2
    if argv[0] == "compare":
        # Reads rerun/results/ against results/ and writes nothing.
        from . import compare
        return compare.main([str(RERUN / "results"), str(RESULTS)])
    t0 = time.time()
    try:
        out = MODES[argv[0]]()
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"done in {time.time() - t0:.0f}s: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
