"""The three statistical tests the explorer uses, written small so they're easy to check.

- fisher(): is a mutation more (or less) common among patients with a yes/no trait?
- logrank(): do patients with the mutation survive longer or shorter?
- bh(): Benjamini-Hochberg false discovery rate correction.
"""
import math

import numpy as np
from scipy import stats


def fisher(mutated, trait):
    """Two-sided Fisher exact test on a 2x2 table.

    mutated, trait: boolean arrays of the same length (no missing values).
    Returns (p, effect) where effect is the log odds ratio with a +0.5
    correction so it is finite when a cell is zero. Positive means the trait
    is more common in mutated patients.
    """
    mutated = np.asarray(mutated, bool)
    trait = np.asarray(trait, bool)
    a = int(np.sum(mutated & trait))
    b = int(np.sum(mutated & ~trait))
    c = int(np.sum(~mutated & trait))
    d = int(np.sum(~mutated & ~trait))
    p = stats.fisher_exact([[a, b], [c, d]]).pvalue
    effect = math.log(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5)))
    return float(p), effect


def logrank(time, event, group):
    """Two-group log-rank test.

    time: follow-up time; event: True if the patient died; group: True for mutated.
    Returns (p, effect) where effect is log(O1/E1) - log(O2/E2), an approximate
    log hazard ratio. Positive means mutated patients die sooner.
    """
    time = np.asarray(time, float)
    event = np.asarray(event, bool)
    group = np.asarray(group, bool)
    death_times = np.unique(time[event])
    o1 = e1 = var = 0.0
    for t in death_times:
        at_risk = time >= t
        n = at_risk.sum()
        n1 = (at_risk & group).sum()
        died = (time == t) & event
        d = died.sum()
        d1 = (died & group).sum()
        o1 += d1
        e1 += d * n1 / n
        if n > 1:
            var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if var == 0:
        return 1.0, 0.0
    chi2 = (o1 - e1) ** 2 / var
    p = float(stats.chi2.sf(chi2, 1))
    o2 = event.sum() - o1
    e2 = event.sum() - e1
    effect = math.log((o1 + 0.5) / (e1 + 0.5)) - math.log((o2 + 0.5) / (e2 + 0.5))
    return p, effect


def bh(pvalues, q=0.05):
    """Benjamini-Hochberg. Returns a boolean array: which p-values are discoveries at FDR q."""
    p = np.asarray(pvalues, float)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    thresholds = q * np.arange(1, m + 1) / m
    passed = p[order] <= thresholds
    keep = np.zeros(m, bool)
    if passed.any():
        k = np.nonzero(passed)[0].max()
        keep[order[: k + 1]] = True
    return keep
