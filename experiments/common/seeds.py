"""The integer seed of every random stream of the trained and scored experiments, one function or constant per role,
and the check that the streams of one computation are distinct.

A role's seed is a function of the training seed s, and of a chunk k, an ensemble index or a budget slot where the
role holds several streams. The NumPy roles seed ``np.random.default_rng``; two Torch roles seed the network
initialisation and the training minibatches.

Streams shared by design:
  * every neural cohort trains through ``training.train_and_checkpoint`` with the same network, batch shape and jump
    intensity, so on one device training seed s starts from the same initial network and draws the same minibatch
    variates in every cohort; the two nonlinear-mean strengths are a paired comparison on these common draws;
  * the pilot batch A and the scoring batch B of training seed s have the same seed in every cohort, and every
    benchmark draws its increments and initial condition in the same order on the same grid, so the cohorts share
    the underlying normal and Poisson variates of each batch;
  * the candidate-statistics, checkpoint-selection and inventory-control studies recompute a checkpoint's frozen
    pilot statistics from the production pilot batch A of its seed.
The training seeds of one cohort are independent replicates: no stream of one training seed is a stream of another.
"""
import numbers

import numpy as np

# Where each role's seeds start. A role with one stream per training seed s uses base + s; the chunked roles add
# CHUNK_STRIDE per chunk and the inventory-control roles their own strides, given at their functions.
#
#   Torch generators
#     network initialisation                     s                      (init_seed)
#     minibatches on a CPU device                CPU_BATCH_BASE + s     (training_batch_seed; s + 1 on other devices)
#   NumPy generators
#     LSMC regression cloud                      LSMC_REGRESSION_BASE
#     LSMC development sweep, clouds A and B     LSMC_DEV_REGRESSION_BASE, LSMC_DEV_DIAGNOSTIC_BASE
#     held-out batch (one stream)                HELDOUT_SEED
#     pilot batch A                              PILOT_BASE
#     candidate-statistics batch C (chunked)     CANDIDATE_BASE
#     scoring batch B                            SCORE_BASE
#     checkpoint-selection batch S               SELECTION_BASE
#     checkpoint-selection test cohort T (chunked)  SELECTION_TEST_BASE
#     state-nonlinear reference validation (one stream)  STATE_VALIDATION_SEED
#     inventory control: cohorts A and B, refinement, population, identity recheck
#                                                INVENTORY_STREAM_FLOOR, + 1e6, INVENTORY_REFINE_BASE,
#                                                INVENTORY_POPULATION_BASE, INVENTORY_RECHECK_BASE
LSMC_REGRESSION_BASE = 10_000
LSMC_DEV_REGRESSION_BASE = 20_000
LSMC_DEV_DIAGNOSTIC_BASE = 30_000
# CPU minibatch seeds lie in [CPU_BATCH_BASE, 2 * CPU_BATCH_BASE), above every initialisation seed.
CPU_BATCH_BASE = 3_000_000
HELDOUT_SEED = 4_000_000
PILOT_BASE = 5_000_000
CANDIDATE_BASE = 7_000_000
SCORE_BASE = 9_000_000
SELECTION_BASE = 11_000_000
SELECTION_TEST_BASE = 13_000_000
STATE_VALIDATION_SEED = 17_000_000
CHUNK_STRIDE = 100_000
# Every inventory-control ensemble stream lies at or above this floor, above every other numpy stream.
INVENTORY_STREAM_FLOOR = 60_000_000
INVENTORY_REFINE_BASE = 62_000_000
INVENTORY_POPULATION_BASE = 63_000_000
INVENTORY_RECHECK_BASE = 64_000_000


def _seed(seed):
    if not isinstance(seed, numbers.Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"training seed {seed!r} is not a nonnegative integer")
    return int(seed)


def init_seed(seed):
    """Seed of the torch CPU generator that draws the initial network of training seed s, on every training device."""
    return _seed(seed)


def training_batch_seed(seed, device):
    """Seed of the torch generator on device that draws the training minibatches of training seed s.

    On a CPU device the minibatch generator and the initialisation generator are both Mersenne twisters, so the
    minibatch seed is CPU_BATCH_BASE + s, which differs from every initialisation seed below CPU_BATCH_BASE. On any
    other device the minibatch generator is that device's own generator, seeded with s + 1.
    """
    seed = _seed(seed)
    import torch    # only the device name is parsed; the closed-form studies import this module without torch

    if torch.device(device).type != "cpu":
        return seed + 1
    if seed >= CPU_BATCH_BASE:
        raise ValueError(f"CPU training seeds must be below {CPU_BATCH_BASE}, where the CPU minibatch seeds start; "
                         f"got {seed}")
    return CPU_BATCH_BASE + seed


def lsmc_regression_seed(seed):
    """The regression cloud of the production Picard/LSMC producer of training seed s."""
    return LSMC_REGRESSION_BASE + _seed(seed)


def lsmc_dev_regression_seed(seed):
    """Regression cloud A of the LSMC development sweep on development seed s."""
    return LSMC_DEV_REGRESSION_BASE + _seed(seed)


def lsmc_dev_diagnostic_seed(seed):
    """Diagnostic cloud B of the LSMC development sweep on development seed s."""
    return LSMC_DEV_DIAGNOSTIC_BASE + _seed(seed)


def pilot_seed(seed):
    """The production pilot batch A of a training seed: the stream its frozen statistics are drawn from."""
    return PILOT_BASE + _seed(seed)


def candidate_chunk_seed(seed, k):
    """Chunk k of the candidate-statistics batch C of a training seed."""
    return CANDIDATE_BASE + _seed(seed) + CHUNK_STRIDE * k


def score_seed(seed):
    """The production scoring batch B of a training seed, shared with its exact reference."""
    return SCORE_BASE + _seed(seed)


def selection_seed(seed):
    """Selection batch S of the checkpoint-selection study, common to every checkpoint of a training seed."""
    return SELECTION_BASE + _seed(seed)


def selection_test_seed(seed, k):
    """Chunk k of the checkpoint-selection test cohort T, common to every checkpoint of a training seed."""
    return SELECTION_TEST_BASE + _seed(seed) + CHUNK_STRIDE * k


def inventory_cohort_seeds(seed, cohort, n):
    """The n ensembles of inventory-control cohort "A" or "B" of a training seed."""
    base = {"A": INVENTORY_STREAM_FLOOR, "B": INVENTORY_STREAM_FLOOR + 1_000_000}[cohort]
    return [base + 10_000 * _seed(seed) + k for k in range(n)]


def inventory_refine_seeds(seed, slot, n):
    """The n refinement ensembles of the inventory checkpoint in budget slot slot of a training seed."""
    return [INVENTORY_REFINE_BASE + 10_000 * _seed(seed) + 100 * slot + k for k in range(n)]


def inventory_population_seeds(seed, n):
    """The n population ensembles of the candidate's own mean path at the late inventory checkpoint of a seed."""
    return [INVENTORY_POPULATION_BASE + 100 * _seed(seed) + k for k in range(n)]


def inventory_recheck_seeds(seed, slot, n):
    """The n identity-recheck ensembles of the inventory checkpoint in budget slot slot of a training seed."""
    return [INVENTORY_RECHECK_BASE + 10_000 * _seed(seed) + 100 * slot + k for k in range(n)]


def calibration_rng(seed):
    """The generator of a closed-form study's calibration batch: the first child of SeedSequence(seed), independent of
    the scoring stream default_rng(seed) and of every other child of the same root."""
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])


def collisions(streams):
    """{seed: [labels]} of every seed that more than one labelled stream of streams, (label, seed) pairs, draws."""
    by_seed = {}
    for label, seed in streams:
        by_seed.setdefault(int(seed), []).append(label)
    return {seed: labels for seed, labels in sorted(by_seed.items()) if len(labels) > 1}


def check_distinct(streams, where):
    """Raise ValueError naming the shared seeds unless the labelled streams, (label, seed) pairs, are distinct."""
    shared = collisions(streams)
    if shared:
        listed = "; ".join(f"seed {seed} is drawn by {' and '.join(labels)}"
                           for seed, labels in list(shared.items())[:5])
        raise ValueError(f"{where}: overlapping random streams ({len(shared)} shared seeds): {listed}")
