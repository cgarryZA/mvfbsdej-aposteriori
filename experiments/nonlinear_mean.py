"""Paired nonlinear-mean jump study: two law strengths trained and scored with the scalar benchmark's protocol.

Both strengths are trained on the same seeds on the CPU with one thread, so training seed s of either strength starts from the
same initial network and draws the same minibatch variates, and it is scored on the same pilot and scoring batches:
the strengths are paired seed by seed. The seeds are independent replicates.
"""
from pathlib import Path

from mvfbsdej import nonlinear_mean
from .common import cohort_runs
from .common.cohorts import PILOT_PATHS, SCORING_PATHS
from .linear.cohorts import NeuralLinearCohort
from .common.rowchecks import check_split_rows

PAPER = {
    "strengths": [0, 1],
    "seeds": [0, 1, 2, 3, 4],
    "budgets": [0, 100, 400, 800, 1600, 3200],
    "N": 40,
    "batch": 2048,
    "B_A": PILOT_PATHS,
    "B_B": SCORING_PATHS,
}


class NonlinearMeanCohort(NeuralLinearCohort):
    """A paired cohort, trained and scored on the CPU with one thread whatever device the run selects. Both are
    recorded for that setup: the CPU draws the minibatches and its reductions are independent of the core count."""
    training_device = scoring_device = "cpu"
    cpu_threads = 1


def cohort(strength, **kwargs):
    """The cohort nonlinear_mean_<strength> of law strength 0 or 1: trained and scored as the linear validation cohort,
    with the coefficients, exact reference, training loss and estimator model of mvfbsdej.nonlinear_mean."""
    if strength not in (0, 1):
        raise ValueError("The paired study uses strengths 0 and 1")
    return NonlinearMeanCohort(name=f"nonlinear_mean_{strength}", p=nonlinear_mean.params(strength),
                              reference=nonlinear_mean.build_reference, training_loss=nonlinear_mean.training_loss,
                              scoring_model=nonlinear_mean.model, **kwargs)


def _adapter(settings, strength):
    return cohort(strength, N=settings["N"], batch=settings["batch"])


def train(settings, results_dir, device):
    """Train every (strength, seed) from scratch and write the checkpoints and their index under results_dir."""
    for strength in settings["strengths"]:
        cohort_runs.train_cohort(_adapter(settings, strength), settings["seeds"], settings["budgets"],
                                 str(results_dir), device)


def score(settings, results_dir, checkpoints_dir, device):
    """Score the checkpoints under checkpoints_dir, after checking their index, and write the two cohort artifacts under
    results_dir; returns their paths."""
    strengths = settings["strengths"]
    adapters = {k: _adapter(settings, k) for k in strengths}
    indexes = {k: cohort_runs.read_index(adapters[k], settings["seeds"], settings["budgets"], checkpoints_dir)
               for k in strengths}
    for k in strengths:
        cohort_runs.score_cohort(
            adapters[k], indexes[k], settings["B_A"], settings["B_B"], checkpoints_dir, results_dir, device,
            check=lambda art, k=k: check_split_rows(art["rows"], settings["budgets"], settings["seeds"],
                                                    where=adapters[k].name))
    return [Path(cohort_runs.scores_path(results_dir, adapters[k].name)) for k in strengths]
