"""Correlations of the estimator against the error, as the studies summarise their rows."""
import numpy as np


def safe_log_corr(E, D):
    """Pearson correlation of log(E) against log(D); nan unless at least 3 finite positive pairs with nonzero variance remain."""
    E = np.asarray(E, dtype=float)
    D = np.asarray(D, dtype=float)
    m = np.isfinite(E) & np.isfinite(D) & (E > 0.0) & (D > 0.0)
    if int(np.count_nonzero(m)) < 3:
        return float("nan")
    le = np.log(E[m])
    ld = np.log(D[m])
    if np.var(le) <= 0.0 or np.var(ld) <= 0.0:
        return float("nan")
    return float(np.corrcoef(le, ld)[0, 1])


def pearson(x, y):
    """Pearson correlation of x and y; nan when either is constant."""
    x, y = np.asarray(x, float) - np.mean(x), np.asarray(y, float) - np.mean(y)
    d = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.sum(x * y) / d) if d > 0 else float("nan")


def centred_log_corr(E, D, groups):
    """Pearson correlation of log E against log D after centring each within its group (groups[i] labels the i-th
    pair); nan when either centred series is constant. E and D must be positive."""
    lE, lD = np.log(np.asarray(E, float)), np.log(np.asarray(D, float))
    groups = np.asarray(groups)
    cE, cD = np.empty_like(lE), np.empty_like(lD)
    for g in np.unique(groups):
        m = groups == g
        cE[m], cD[m] = lE[m] - lE[m].mean(), lD[m] - lD[m].mean()
    return pearson(cE, cD)
