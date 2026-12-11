"""Paired bootstrap interval of a mean difference, resampling items or whole clusters (reports or documents).

Requirements of one report are correlated, so the paper resamples reports: each resample draws as many reports
as there are, with replacement, and averages the differences of all requirements of the drawn reports.
"""
import numpy as np


def interval(diff, groups=None, n_boot=10000, seed=0, level=0.95):
    """Mean of `diff` and its percentile interval. With `groups` (one label per item), whole groups are
    resampled (cluster bootstrap); without, single items are. Returns (mean, low, high)."""
    d = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    if groups is None:
        bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    else:
        _, g = np.unique(np.asarray(groups).astype(str), return_inverse=True)
        sums, counts = np.bincount(g, weights=d), np.bincount(g).astype(float)
        idx = rng.integers(0, len(sums), (n_boot, len(sums)))
        bs = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(bs, [(1 - level) / 2, (1 + level) / 2])
    return float(d.mean()), float(lo), float(hi)


def cr2_interval(diff, groups, level=0.95):
    """Mean of `diff` and a small-cluster interval: the cluster-robust standard error with the CR2 correction of
    Bell and McCaffrey (2002), which for a mean divides the squared residual sum of cluster g by 1 - n_g / N, and
    Student-t quantiles with G - 1 degrees of freedom (G clusters). Suited to few clusters, where the percentile
    bootstrap tends to be too narrow. Returns (mean, low, high)."""
    from scipy.stats import t as student_t
    d = np.asarray(diff, dtype=float)
    _, g = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    n, G = len(d), g.max() + 1
    e = np.bincount(g, weights=d - d.mean())
    ng = np.bincount(g).astype(float)
    se = np.sqrt(np.sum(e ** 2 / (1 - ng / n))) / n
    q = student_t.ppf((1 + level) / 2, G - 1)
    return float(d.mean()), float(d.mean() - q * se), float(d.mean() + q * se)


def n_better(diff, groups):
    """Number of groups whose mean difference is positive, and the number of groups."""
    _, g = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    m = np.bincount(g, weights=np.asarray(diff, dtype=float)) / np.bincount(g)
    return int((m > 0).sum()), len(m)
