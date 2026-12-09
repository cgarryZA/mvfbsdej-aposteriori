"""The checked rows of a scored split-sample cohort, as every figure and fragment that reads one takes them."""
from experiments.common import cohort_runs, cohorts, results_io
from experiments.common.rowchecks import check_split_artifact
from experiments.linear.lsmc import blind_seal


def checked_rows(bench, results_dir, cohort=None):
    """The rows of one cohort's artifact once it is the complete cohort of the settings cohort (seeds, budgets, B_A,
    B_B); by default the published cohort COHORTS[bench]. The LSMC artifact is also checked against the blind seal by
    the rule of experiments.linear.lsmc.blind_seal. A fragment that describes how the checkpoints were trained takes
    that from cohort_runs.recorded_training, never from an adapter's defaults."""
    path = cohort_runs.scores_path(results_dir, bench)
    art = results_io.read_json(path)
    c = cohorts.COHORTS[bench] if cohort is None else cohort
    check_split_artifact(art, c["budgets"], c["seeds"], c["B_A"], c["B_B"], where=path, benchmark=bench)
    if bench == "lsmc":
        blind_seal.verify(results_dir)
    return art["rows"]
