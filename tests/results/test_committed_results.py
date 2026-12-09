"""The committed results tree is complete: every saved result a study declares is present, and every scored cohort
links only checkpoints that its index lists and that exist."""
import json

import pytest

from experiments import runner

RESULTS = runner.ROOT / "results"


CLOSED_FORM = [name for name in runner.STUDIES if runner.closed_form_results(name)]


def test_the_closed_form_studies_are_the_twelve_with_compute_and_no_training():
    assert len(CLOSED_FORM) == 12 and "state_nonlinear.study" not in CLOSED_FORM


@pytest.mark.parametrize("name", CLOSED_FORM)
def test_every_declared_result_is_committed(name):
    missing = [r for r in runner.closed_form_results(name) if not (RESULTS / r).is_file()]
    assert not missing, f"{name}: missing under results/: {missing}"


SCORED = sorted(p for p in RESULTS.rglob("scores.json") if (p.parent / "checkpoints.json").is_file())


def test_some_scored_cohort_is_committed():
    assert SCORED


@pytest.mark.parametrize("scores", SCORED, ids=lambda p: p.parent.relative_to(RESULTS).as_posix())
def test_a_scored_cohort_links_only_indexed_checkpoints_that_exist(scores):
    cohort = scores.parent
    index = json.loads((cohort / "checkpoints.json").read_text(encoding="utf-8"))
    indexed = {cell["path"] for cell in index["cells"].values()}
    absent = sorted(p for p in indexed if not (cohort / p).is_file())
    assert not absent, f"{cohort}: indexed checkpoints missing: {absent}"
    rows = json.loads(scores.read_text(encoding="utf-8"))["rows"]
    unindexed = sorted({r["ckpt"] for r in rows} - indexed)
    assert not unindexed, f"{scores}: rows link checkpoints the index does not list: {unindexed}"


def test_the_frozen_lsmc_configuration_is_the_committed_selection():
    """Production reads linear.cohorts.FROZEN and never the tuning tree, so the two are kept in two places: the
    settings they share must agree with the selection saved from the development sweep."""
    from experiments.linear.cohorts import FROZEN
    selected = json.loads((RESULTS / "linear/lsmc/tuning/selected_config.json").read_text(encoding="utf-8"))
    shared = ("basis", "ridge", "theta", "continuation")
    assert {k: selected[k] for k in shared} == {k: FROZEN[k] for k in shared}


def test_the_committed_lsmc_scores_reproduce_the_committed_blind_seal():
    """Every sealed E_pi equals the one in the committed LSMC scores, at the sealed batch sizes and cell set."""
    from experiments.common.cohorts import COHORTS
    from experiments.linear.lsmc import blind_seal
    cohort = COHORTS["lsmc"]
    assert blind_seal.verify(RESULTS) == len(cohort["seeds"]) * len(cohort["budgets"])
