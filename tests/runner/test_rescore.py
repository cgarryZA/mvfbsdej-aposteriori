"""The real checkpoint and rescore path of the runner on one worked example."""
import json
from functools import partial

import numpy as np
import pytest
import torch

from experiments import nonlinear_mean, split_sample_cohorts, runner
from experiments.linear.cohorts import NeuralLinearCohort
from mvfbsdej.methods import neural
from experiments.common.rowchecks import checkpoint_relpath

COHORT = dict(seeds=[0], budgets=[0], B_A=2, B_B=2)


def test_a_rescored_zero_output_checkpoint_has_its_worked_estimator(tmp_path, monkeypatch):
    """A saved validation network whose output layer is zero is the candidate Y = Z = U = 0 on one time step. The
    two prescribed paths start at -1 and 1 and carry Brownian increments -1 and 1 and compensated jump increments
    -1 and 1, for the pilot and for the scoring. The estimator channels E_X0, E_YT, E_CX, E_CY are then 0, 4, 0 and
    1, and the score is exactly 5, which the rescored result must report. The saved artifact beside the checkpoint
    was scored on the same paths doubled, a different value."""
    adapter = NeuralLinearCohort(N=1, hidden=4, layers=1)
    net = neural.initial_net(adapter.hidden, adapter.layers, 0)
    with torch.no_grad():
        net.net[-1].weight.zero_()
    saved = tmp_path / "saved"
    pack = saved / "linear" / "neural"
    (pack / "ckpt").mkdir(parents=True)
    torch.save({"state_dict": net.state_dict(), "budget": 0, "train_seed": 0, "hidden": adapter.hidden,
                "layers": adapter.layers, "cohort": "validation"}, pack / "ckpt" / "0_0.pt")
    (pack / "checkpoints.json").write_text(json.dumps({
        "_config": {"seeds": [0], "budgets": [0]},
        "cells": {"0_0": {"path": checkpoint_relpath(0, 0)}}}), encoding="utf-8")

    def rescore(run, scale):
        paths = tuple(scale * a for a in (np.array([[-1.0], [1.0]]), np.array([[-1.0], [1.0]]), np.array([-1.0, 1.0])))
        monkeypatch.setattr(NeuralLinearCohort, "_driving", lambda self, seed, n: paths)
        return runner.rescore_results(tmp_path / run, settings={"split_sample_cohorts": {"validation": COHORT}}, dev="cpu",
                                      studies=["split_sample_cohorts"], saved=saved)

    monkeypatch.setattr(split_sample_cohorts, "make_adapter", lambda bench: adapter)
    previous = rescore("previous", 2.0) / "linear" / "neural" / "scores.json"
    (pack / "scores.json").write_bytes(previous.read_bytes())
    results = rescore("run", 1.0)

    art = json.loads((results / "linear" / "neural" / "scores.json").read_text(encoding="utf-8"))
    (row,) = art["rows"]
    assert [row[k] for k in ("E_X0", "E_YT", "E_CX", "E_CY")] == pytest.approx([0.0, 4.0, 0.0, 1.0], abs=1e-6)
    assert row["E_pi_plugin"] == pytest.approx(5.0, abs=1e-6)
    assert json.loads((pack / "scores.json").read_text(encoding="utf-8"))["rows"][0]["E_pi_plugin"] != row["E_pi_plugin"]


def _dispatch(monkeypatch, calls):
    """Replace the execution of a study step by a record of (study, step, settings, device)."""
    monkeypatch.setattr(runner, "device", lambda: "cuda")
    monkeypatch.setattr(runner, "_step", lambda name, step, s, results_dir, *args: calls.append((name, step, s, args[-1])))


@pytest.mark.parametrize("run", ["rescore_results", "retrain_results"])
@pytest.mark.parametrize("key", ["run_split", "split_sample_cohort"])
def test_a_settings_key_that_is_not_a_study_raises_before_anything_runs(tmp_path, monkeypatch, run, key):
    """Every key of settings names a study. Any other, an old short name or a misspelling, raises the same error
    listing the valid names, before results_dir is created, saved results are copied or a step is dispatched."""
    calls = []
    _dispatch(monkeypatch, calls)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"unknown settings .*'split_sample_cohorts'.*'nonlinear_mean'") as info:
        getattr(runner, run)(out, settings={key: {"validation": COHORT}}, dev="cpu")
    assert repr(key) in str(info.value)
    assert calls == [] and not out.exists()


@pytest.mark.parametrize("run", ["rescore_results", "retrain_results"])
def test_the_reduced_override_and_the_requested_device_reach_dispatch(tmp_path, monkeypatch, run):
    """The settings of a study reach its steps unchanged, and dev, given by keyword, is the device of the step even
    when device() would choose another; a positional second argument is a TypeError."""
    calls = []
    _dispatch(monkeypatch, calls)
    override = {"validation": COHORT}
    kwargs = {"saved": tmp_path / "saved"} if run == "rescore_results" else {}
    getattr(runner, run)(tmp_path / "out", settings={"split_sample_cohorts": override}, dev="cpu",
                         studies=["split_sample_cohorts"], **kwargs)
    assert calls and all(c[0] == "split_sample_cohorts" and c[2] is override and c[3] == "cpu" for c in calls)
    calls.clear()
    getattr(runner, run)(tmp_path / "out2", studies=["split_sample_cohorts"], **kwargs)
    assert calls and all(c[3] == "cuda" for c in calls)
    with pytest.raises(TypeError):
        getattr(runner, run)(tmp_path / "out3", "cpu")
    assert not (tmp_path / "out3").exists()


class _Reached(Exception):
    """A step reached the device a test records, where no CUDA exists to run on."""


@pytest.mark.parametrize("study", ["linear_validation", "nonlinear_mean"])
def test_the_paired_cohorts_run_on_one_cpu_thread_when_the_run_selects_cuda(tmp_path, monkeypatch, study):
    """With device() selecting CUDA, the nonlinear-mean training, scoring and candidate-statistics rows train, load and
    score on the CPU with one thread, and the recorded scoring devices say so; the validation cohort of another study is
    handed CUDA."""
    seen = []
    train, load = NeuralLinearCohort.train_and_checkpoint, NeuralLinearCohort.load_net

    def record(kind, original):
        def wrapped(self, *args):
            device = args[-1]
            seen.append((kind, self.name, device, torch.get_num_threads()))
            if torch.device(device).type == "cuda":
                raise _Reached
            return original(self, *args)
        return wrapped
    monkeypatch.setattr(NeuralLinearCohort, "train_and_checkpoint", record("train", train))
    monkeypatch.setattr(NeuralLinearCohort, "load_net", record("load", load))
    monkeypatch.setattr(runner, "device", lambda: "cuda")
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        if study == "linear_validation":
            with pytest.raises(_Reached):
                runner.retrain_results(tmp_path / "out", studies=["split_sample_cohorts"],
                                       settings={"split_sample_cohorts": {"validation": dict(COHORT, N=1)}})
            assert seen == [("train", "validation", "cuda", 2)]
            return
        reduced = dict(strengths=[0, 1], seeds=[0], budgets=[0, 2], N=2, batch=4, B_A=4, B_B=4)
        # The candidate-statistics study opens its nonlinear cohorts at the paper's size; open them at the reduced one.
        monkeypatch.setattr(nonlinear_mean, "cohort", partial(nonlinear_mean.cohort, N=2, batch=4))
        stats = dict(benchmarks=["nonlinear_mean_0", "nonlinear_mean_1"], B_A=4, B_B=4, B_C=8, C_CHUNK=4)
        out = runner.retrain_results(
            tmp_path / "out", studies=["nonlinear_mean", "solver_comparisons.candidate_stats_effectivity"],
            settings={"nonlinear_mean": reduced, "solver_comparisons.candidate_stats_effectivity": stats})
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(threads)
    assert {(name, device, n) for _, name, device, n in seen} == {
        ("nonlinear_mean_0", "cpu", 1), ("nonlinear_mean_1", "cpu", 1)}
    assert {kind for kind, *_ in seen} == {"train", "load"}
    art = json.loads((out / "solver_comparisons" / "candidate_stats_effectivity.json").read_text(encoding="utf-8"))
    assert art["scoring_devices"] == {"nonlinear_mean_0": "cpu", "nonlinear_mean_1": "cpu"}
    for strength in (0, 1):
        scores = json.loads((out / "nonlinear_mean" / f"strength_{strength}" / "scores.json").read_text(
            encoding="utf-8"))
        assert scores["fingerprint"]["device_norm"] == "cpu"
