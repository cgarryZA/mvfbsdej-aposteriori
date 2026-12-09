"""The blind seal of the LSMC cohort: comparing a seal with its reveal, scoring that stops when a run disagrees with
its own seal, and a rescore of an archived pack that records its discrepancy."""
import pytest

from experiments import split_sample_cohorts
from experiments.common import results_io
from experiments.linear.lsmc import blind_seal
from tests.helpers import edit_json, files_under


def _seal_pair():
    rows = [dict(train_seed=s, budget=b, E_pi_plugin=0.5 + s + b / 10) for s in (0, 1) for b in (0, 3)]
    return {"B_A": 2000, "B_B": 1000, "rows": rows}, {"B_A": 2000, "B_B": 1000, "rows": [dict(r) for r in rows]}


@pytest.mark.parametrize("side", ["seal", "full"])
@pytest.mark.parametrize("change, match", [
    (lambda d: d.update(rows=[]), "has no rows"),
    (lambda d: d["rows"].append(dict(d["rows"][0])), "duplicate cell seed 0 K=0"),
    (lambda d: d["rows"][1].update(E_pi_plugin=True), "seed 0 K=3 has no finite E_pi_plugin"),
])
def test_a_seal_or_reveal_with_malformed_rows_is_refused(side, change, match):
    seal, full = _seal_pair()
    change(seal if side == "seal" else full)
    with pytest.raises(ValueError, match=match):
        blind_seal.compare(seal, full)


def test_the_seal_and_reveal_must_hold_the_same_cells():
    seal, full = _seal_pair()
    full["rows"][3]["budget"] = 4
    with pytest.raises(ValueError, match=r"cell set mismatch: sealed-only \[\(1, 3\)\], revealed-only \[\(1, 4\)\]"):
        blind_seal.compare(seal, full)


@pytest.mark.parametrize("change", [lambda seal, full: full.update(B_A=4000), lambda seal, full: seal.pop("B_B")])
def test_the_reveal_must_be_scored_at_the_sealed_batch_sizes(change):
    seal, full = _seal_pair()
    change(seal, full)
    with pytest.raises(ValueError, match="batch sizes differ between seal and reveal"):
        blind_seal.compare(seal, full)


def test_estimates_are_compared_exactly():
    seal, full = _seal_pair()
    assert blind_seal.compare(seal, full) == 4
    full["rows"][2]["E_pi_plugin"] += 1e-15
    with pytest.raises(ValueError, match="differs between seal and reveal in 1/4"):
        blind_seal.compare(seal, full)


def test_a_discrepancy_names_its_extent_size_and_cells():
    """Sealed 0.5 and 1.8 are revealed as 0.75 and 2.0: two of four cells differ, the largest absolute difference is
    0.25 at seed 0, K = 0 and the largest relative one 0.25 / 0.5 there too; the cell of seed 1, K = 3, differing by
    0.2 of 1.8, is neither."""
    seal, full = _seal_pair()
    assert blind_seal.discrepancy(seal, full) is None
    full["rows"][0]["E_pi_plugin"], full["rows"][3]["E_pi_plugin"] = 0.75, 2.0
    found = blind_seal.discrepancy(seal, full)
    assert (found["cells"], found["differing"]) == (4, 2)
    worst = dict(train_seed=0, budget=0, ckpt="ckpt/0_0.pt", sealed=0.5, revealed=0.75)
    assert found["largest_absolute"] == dict(worst, difference=0.25)
    assert found["largest_relative"] == dict(worst, difference=0.5)
    assert "in 2/4 cells" in blind_seal.describe(found) and "seed 0 K=0 (ckpt/0_0.pt" in blind_seal.describe(found)


def _sealed_cell(tmp_path):
    """One LSMC cell trained, sealed and scored in its own tree; returns the settings, the tree and its artifact."""
    res = tmp_path / "results"
    settings = {"lsmc": {"seeds": [0], "budgets": [0], "B_A": 200, "B_B": 100}}
    split_sample_cohorts.train(settings, str(res), "cpu")
    artifact = res / "linear" / "lsmc" / "scores.json"
    assert split_sample_cohorts.score(settings, str(res), str(res), "cpu") == [str(artifact)]
    return settings, res, artifact


def _double_the_sealed_estimate(res):
    edit_json(res / "linear" / "lsmc" / "blind_epi.json",
              lambda seal: seal["rows"][0].__setitem__("E_pi_plugin", 2 * seal["rows"][0]["E_pi_plugin"]))


def test_scores_that_differ_from_the_seal_of_their_own_run_are_refused_and_the_last_artifact_kept(tmp_path):
    """The sealed E_pi is changed after the first scoring, so a second scoring in the same tree raises before it
    writes."""
    settings, res, artifact = _sealed_cell(tmp_path)
    last = artifact.read_bytes()
    _double_the_sealed_estimate(res)
    with pytest.raises(ValueError, match="E_pi differs between seal and reveal in 1/1 cells"):
        split_sample_cohorts.score(settings, str(res), str(res), "cpu")
    assert artifact.read_bytes() == last


def test_a_rescore_of_an_archived_pack_copies_a_reproduced_seal_and_records_a_discrepancy_otherwise(tmp_path):
    """Rescored into a fresh tree, the scores equal the archived seal: the seal is copied beside them and the artifact
    records no discrepancy. With the archived seal doubled, the same rescore still writes its scores, records that
    the one cell differs by half the sealed value and copies no seal; verify accepts that tree, and refuses it once a
    seal is placed beside the scores."""
    settings, res, artifact = _sealed_cell(tmp_path)
    same, drifted = tmp_path / "same", tmp_path / "drifted"
    split_sample_cohorts.score(settings, str(same), str(res), "cpu")
    assert (same / "linear" / "lsmc" / "blind_epi.json").read_bytes() ==         (res / "linear" / "lsmc" / "blind_epi.json").read_bytes()
    assert results_io.read_json(same / "linear" / "lsmc" / "scores.json")["rows"] ==         results_io.read_json(artifact)["rows"]
    assert blind_seal.verify(same) == 1

    _double_the_sealed_estimate(res)
    split_sample_cohorts.score(settings, str(drifted), str(res), "cpu")
    art = results_io.read_json(drifted / "linear" / "lsmc" / "scores.json")
    found = art[blind_seal.DISCREPANCY]
    assert (found["cells"], found["differing"]) == (1, 1)
    assert found["largest_relative"]["difference"] == pytest.approx(0.5, rel=1e-12)
    assert found["largest_relative"]["revealed"] == art["rows"][0]["E_pi_plugin"]
    assert files_under(drifted) == ["linear/lsmc/scores.json"]
    assert blind_seal.verify(drifted) == 1
    blind_seal.write_seal(blind_seal.load_seal(res), drifted)
    with pytest.raises(ValueError, match="yet a seal is saved beside them"):
        blind_seal.verify(drifted)


def test_a_drifting_rescore_into_a_reused_directory_drops_the_seal_of_the_earlier_run(tmp_path):
    """A matching rescore leaves the archived seal beside its scores. A rescore against a seal of other batch sizes
    fails and leaves that tree as it was; a drifting rescore into the same directory replaces the scores and removes
    the seal, so verify accepts the final tree."""
    settings, res, artifact = _sealed_cell(tmp_path)
    out = tmp_path / "out"
    split_sample_cohorts.score(settings, str(out), str(res), "cpu")
    assert blind_seal.verify(out) == 1
    assert files_under(out) == ["linear/lsmc/blind_epi.json", "linear/lsmc/scores.json"]
    kept = {p: p.read_bytes() for p in (out / "linear" / "lsmc").iterdir()}

    edit_json(res / "linear" / "lsmc" / "blind_epi.json", lambda seal: seal.update(B_A=999))
    with pytest.raises(ValueError, match="batch sizes differ"):
        split_sample_cohorts.score(settings, str(out), str(res), "cpu")
    assert {p: p.read_bytes() for p in (out / "linear" / "lsmc").iterdir()} == kept
    assert blind_seal.verify(out) == 1

    edit_json(res / "linear" / "lsmc" / "blind_epi.json", lambda seal: seal.update(B_A=200))
    _double_the_sealed_estimate(res)
    split_sample_cohorts.score(settings, str(out), str(res), "cpu")
    assert files_under(out) == ["linear/lsmc/scores.json"]
    assert blind_seal.verify(out) == 1
