r"""Split-sample cohorts of the linear neural validation solver, the inventory solver and the Picard/LSMC producer.
Each scored row holds the reference-free plug-in estimator E_pi and, beside it, the error D_pi against the exact
reference.

Each cohort is trained into its directory under ``<results_dir>`` (``cohort_runs.cohort_path``: checkpoints plus
``checkpoints.json``) and scored from a checkpoint pack into ``scores.json`` beside it.
"""
import os

from .common import cohort_runs
from .common.rowchecks import effectivity_band
from .common.cohorts import COHORTS as PAPER, make_adapter  # noqa: F401 (PAPER: the settings the runner reads)
from .linear.lsmc import blind_seal


def train(settings, results_dir, device):
    """Train every cohort in settings from scratch into results_dir; the LSMC cohort is sealed right after training."""
    for bench, c in settings.items():
        adapter = make_adapter(bench)
        print(f"=== train {bench} | device={device} seeds={c['seeds']} "
              f"budgets={c['budgets']} ===", flush=True)
        cohort_runs.train_cohort(adapter, c["seeds"], c["budgets"], results_dir, device)
        if bench == "lsmc":
            blind_seal.seal(c, results_dir)


def score(settings, results_dir, checkpoints_dir, device):
    """Score every cohort in settings from the checkpoint pack under the results tree checkpoints_dir into results_dir.

    Every checkpoint file (and, for LSMC, the blind seal) is checked before anything is written. A cohort with a row
    whose D_pi/E_pi band ratio is undefined, or an LSMC artifact whose cells or batch sizes are not the sealed ones,
    is not written: it raises ValueError and an artifact already at that path is left as it was. The E_pi of the LSMC
    artifact is compared with the seal by the rule of linear.lsmc.blind_seal: scores of the run that wrote the seal
    (checkpoints_dir is results_dir) must equal it exactly, while scores recomputed from an archived pack are written
    with any discrepancy recorded.
    """
    own_seal = os.path.realpath(results_dir) == os.path.realpath(checkpoints_dir)
    packs = []
    for bench, c in settings.items():
        adapter = make_adapter(bench)
        index = cohort_runs.read_index(adapter, c["seeds"], c["budgets"], checkpoints_dir)
        seal = blind_seal.load_seal(checkpoints_dir) if bench == "lsmc" else None
        packs.append((bench, c, adapter, index, seal))
    paths = []
    for bench, c, adapter, index, seal in packs:
        print(f"=== score {bench} | device={device} B_A={c['B_A']:,} B_B={c['B_B']:,} ===",
              flush=True)

        def check(art, bench=bench, seal=seal):
            # While the artifact is still in memory: the band must be defined over its rows, and the revealed LSMC
            # artifact is compared with the blind seal.
            effectivity_band(art["rows"], bench)
            if seal is None:
                return
            if own_seal:
                blind_seal.compare(seal, art)
            elif (found := blind_seal.discrepancy(seal, art)) is not None:
                art[blind_seal.DISCREPANCY] = found
        art = cohort_runs.score_cohort(adapter, index, c["B_A"], c["B_B"], checkpoints_dir, results_dir, device,
                                       check=check)
        cmin, cmax = effectivity_band(art["rows"], bench)
        print(f"    {len(art['rows'])} checkpoints; D_pi/E_pi band [{cmin:.3g}, {cmax:.3g}]", flush=True)
        if blind_seal.DISCREPANCY in art:
            print(f"    blind seal NOT reproduced by this rescore: {blind_seal.describe(art[blind_seal.DISCREPANCY])}",
                  flush=True)
            blind_seal.remove_seal(results_dir)
        elif seal is not None:
            if not own_seal:
                print(f"    blind seal reproduced: all {len(art['rows'])} E_pi values exactly equal", flush=True)
            blind_seal.write_seal(seal, results_dir)
        paths.append(cohort_runs.scores_path(results_dir, bench))
    return paths
