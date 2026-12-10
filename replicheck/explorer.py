"""A small, rule-based stand-in for an automated analysis loop.

It works the way an eager analyst (or an AI agent) often does:

Round 1, scan:      test every gene against every clinical trait and survival.
Round 2, follow up: for every lead (round-1 p < LEAD_P), re-run the same test
                    inside subgroups (each breast cancer subtype, younger vs
                    older patients, node-negative vs node-positive) to see
                    where the effect is "strongest".

Every test it runs is recorded, so we can later ask how many "findings" it made,
how many survive a false discovery rate correction, and how many replicate in a
second, independent cohort.
"""
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from . import stats
from .data import SUBTYPE_TRAITS, TRAITS

LEAD_P = 0.10
MIN_PATIENTS = 30
MIN_MUTATED = 5
MIN_CASES = 5  # patients with the trait, or deaths for survival

OUTCOMES = TRAITS + ["survival"]

SUBGROUPS = {
    "all": lambda c: pd.Series(True, index=c.index),
    "basal": lambda c: c["basal"] == 1,
    "luminal_a": lambda c: c["luminal_a"] == 1,
    "luminal_b": lambda c: c["luminal_b"] == 1,
    "her2_enriched": lambda c: c["her2_enriched"] == 1,
    "under_50": lambda c: c["under_50"] == 1,
    "50_and_over": lambda c: c["under_50"] == 0,
    "node_negative": lambda c: c["node_positive"] == 0,
    "node_positive": lambda c: c["node_positive"] == 1,
}


def follow_up_subgroups(outcome):
    """Subgroups that make sense for an outcome (don't split by the outcome itself)."""
    skip = set()
    if outcome in SUBTYPE_TRAITS:
        skip |= set(SUBTYPE_TRAITS)
    if outcome == "under_50":
        skip |= {"under_50", "50_and_over"}
    if outcome == "node_positive":
        skip |= {"node_negative", "node_positive"}
    return [s for s in SUBGROUPS if s != "all" and s not in skip]


@dataclass
class Test:
    round: int
    gene: str
    outcome: str
    subgroup: str
    n: int
    n_mutated: int
    p: float
    effect: float

    @property
    def key(self):
        return (self.gene, self.outcome, self.subgroup)


def run_test(muts, clinical, gene, outcome, subgroup):
    """Run one test. Returns (n, n_mutated, p, effect), or None if too few patients."""
    mask = SUBGROUPS[subgroup](clinical).to_numpy(bool)
    if outcome == "survival":
        mask &= clinical["os_months"].notna().to_numpy() & clinical["os_event"].notna().to_numpy()
    else:
        mask &= clinical[outcome].notna().to_numpy()
    n = int(mask.sum())
    mutated = muts[gene].to_numpy(bool)[mask]
    n_mut = int(mutated.sum())
    if n < MIN_PATIENTS or n_mut < MIN_MUTATED or n - n_mut < MIN_MUTATED:
        return None
    if outcome == "survival":
        time = clinical["os_months"].to_numpy(float)[mask]
        event = clinical["os_event"].to_numpy(float)[mask] == 1
        if event.sum() < MIN_CASES:
            return None
        p, effect = stats.logrank(time, event, mutated)
    else:
        trait = clinical[outcome].to_numpy(float)[mask] == 1
        if trait.sum() < MIN_CASES or (~trait).sum() < MIN_CASES:
            return None
        p, effect = stats.fisher(mutated, trait)
    return n, n_mut, p, effect


def explore(muts, clinical, genes):
    """Run the two-round loop. Returns a list of Test records, one per test run."""
    tests = []
    leads = []
    for gene in genes:
        for outcome in OUTCOMES:
            r = run_test(muts, clinical, gene, outcome, "all")
            if r is None:
                continue
            t = Test(1, gene, outcome, "all", *r)
            tests.append(t)
            if t.p < LEAD_P:
                leads.append(t)
    for lead in leads:
        for sub in follow_up_subgroups(lead.outcome):
            r = run_test(muts, clinical, lead.gene, lead.outcome, sub)
            if r is not None:
                tests.append(Test(2, lead.gene, lead.outcome, sub, *r))
    return tests


def to_frame(tests):
    return pd.DataFrame([asdict(t) for t in tests])


def policies(df, q=0.05):
    """Add a column per decision rule saying whether each test counts as a finding.

    naive:          p < 0.05 for every test the loop ran
    scan_corrected: FDR correction on the round-1 scan, but round-2 follow-ups judged at p < 0.05
    all_corrected:  FDR correction across every test the loop ran, both rounds
    """
    df = df.copy()
    df["naive"] = df["p"] < 0.05
    scan = (df["round"] == 1).to_numpy()
    sc = np.zeros(len(df), bool)
    sc[scan] = stats.bh(df.loc[scan, "p"].to_numpy(), q)
    sc[~scan] = df.loc[~scan, "p"].to_numpy() < 0.05
    df["scan_corrected"] = sc
    df["all_corrected"] = stats.bh(df["p"].to_numpy(), q)
    return df


POLICIES = ["naive", "scan_corrected", "all_corrected"]


def replicate(df, muts, clinical, cache=None):
    """Re-run each test in another cohort. Adds rep_p, rep_effect, testable, replicated.

    A finding replicates if the second cohort gives p < 0.05 with the same direction of effect.
    """
    cache = {} if cache is None else cache
    rep_p, rep_eff = [], []
    for gene, outcome, sub in zip(df["gene"], df["outcome"], df["subgroup"]):
        key = (gene, outcome, sub)
        if key not in cache:
            cache[key] = run_test(muts, clinical, gene, outcome, sub) if gene in muts.columns else None
        r = cache[key]
        rep_p.append(np.nan if r is None else r[2])
        rep_eff.append(np.nan if r is None else r[3])
    df = df.copy()
    df["rep_p"] = rep_p
    df["rep_effect"] = rep_eff
    df["testable"] = df["rep_p"].notna()
    df["replicated"] = df["testable"] & (df["rep_p"] < 0.05) & (np.sign(df["rep_effect"]) == np.sign(df["effect"]))
    return df
