import numpy as np
import pandas as pd
import pytest
from lifelines.statistics import logrank_test
from scipy import stats as sps

from replicheck import explorer, stats


# ---------- stats ----------

def test_fisher_matches_scipy_and_sign():
    mutated = np.array([1] * 20 + [0] * 80, bool)
    trait = np.array([1] * 15 + [0] * 5 + [1] * 20 + [0] * 60, bool)
    p, effect = stats.fisher(mutated, trait)
    expected = sps.fisher_exact([[15, 5], [20, 60]]).pvalue
    assert p == pytest.approx(expected)
    assert effect > 0  # trait is more common in mutated patients


def test_fisher_finite_with_zero_cell():
    mutated = np.array([1] * 10 + [0] * 10, bool)
    trait = np.array([1] * 10 + [0] * 10, bool)
    p, effect = stats.fisher(mutated, trait)
    assert np.isfinite(effect) and effect > 0 and p < 0.001


def test_logrank_matches_lifelines():
    rng = np.random.default_rng(0)
    n = 300
    group = rng.random(n) < 0.3
    time = rng.exponential(np.where(group, 20, 40))
    time = np.round(time, 0) + 1  # ties, like real follow-up in months
    event = rng.random(n) < 0.7
    p, effect = stats.logrank(time, event, group)
    ref = logrank_test(time[group], time[~group], event[group], event[~group])
    assert p == pytest.approx(ref.p_value, rel=1e-6)
    assert effect > 0  # group dies sooner


def test_logrank_no_events():
    p, effect = stats.logrank([1, 2, 3, 4], [False] * 4, [True, False, True, False])
    assert p == 1.0 and effect == 0.0


def test_bh_known_example():
    p = [0.01, 0.04, 0.03, 0.005, 0.5]
    # sorted: 0.005, 0.01, 0.03, 0.04, 0.5; thresholds 0.01,0.02,0.03,0.04,0.05
    assert stats.bh(p, 0.05).tolist() == [True, True, True, True, False]
    assert stats.bh([0.2, 0.3], 0.05).tolist() == [False, False]
    assert stats.bh([], 0.05).tolist() == []


def test_bh_controls_fdr_under_null():
    rng = np.random.default_rng(1)
    hits = sum(stats.bh(rng.random(200), 0.05).any() for _ in range(400))
    assert hits / 400 < 0.08  # family-wise rate under the global null is about q


# ---------- explorer ----------

def toy_cohort(n=400, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    clinical = pd.DataFrame(index=[f"P{i}" for i in range(n)])
    sub = rng.choice(["basal", "luminal_a", "luminal_b", "her2_enriched"], n, p=[0.2, 0.5, 0.2, 0.1])
    for s in ["basal", "luminal_a", "luminal_b", "her2_enriched"]:
        clinical[s] = (sub == s).astype(float)
    clinical["under_50"] = (rng.random(n) < 0.3).astype(float)
    clinical["node_positive"] = (rng.random(n) < 0.5).astype(float)
    clinical["tumor_over_2cm"] = (rng.random(n) < 0.6).astype(float)
    clinical["stage_3_or_4"] = (rng.random(n) < 0.2).astype(float)
    clinical["os_months"] = rng.exponential(60, n).clip(max=120)
    clinical["os_event"] = (rng.random(n) < 0.4).astype(float)
    muts = pd.DataFrame(index=clinical.index)
    if signal:
        muts["TP53"] = np.where(sub == "basal", rng.random(n) < 0.8, rng.random(n) < 0.15)
    else:
        muts["TP53"] = rng.random(n) < 0.3
    muts["GENEX"] = rng.random(n) < 0.1
    return muts, clinical


def test_explorer_finds_planted_signal_and_follows_up():
    muts, clin = toy_cohort()
    df = explorer.to_frame(explorer.explore(muts, clin, ["TP53", "GENEX"]))
    hit = df[(df.gene == "TP53") & (df.outcome == "basal") & (df.subgroup == "all")]
    assert len(hit) == 1 and hit.p.iloc[0] < 1e-10 and hit.effect.iloc[0] > 0
    follow = df[(df.gene == "TP53") & (df.outcome == "basal") & (df["round"] == 2)]
    assert len(follow) > 0
    # never splits a subtype outcome by subtype
    assert not set(follow.subgroup) & {"basal", "luminal_a", "luminal_b", "her2_enriched"}


def test_follow_up_subgroups_skip_outcome():
    assert "under_50" not in explorer.follow_up_subgroups("under_50")
    assert "node_positive" not in explorer.follow_up_subgroups("node_positive")
    assert "basal" in explorer.follow_up_subgroups("survival")


def test_run_test_skips_tiny_groups():
    muts, clin = toy_cohort(n=40)
    muts["RARE"] = False
    muts.iloc[:2, muts.columns.get_loc("RARE")] = True
    assert explorer.run_test(muts, clin, "RARE", "basal", "all") is None


def test_policies_are_nested():
    muts, clin = toy_cohort()
    df = explorer.policies(explorer.to_frame(explorer.explore(muts, clin, ["TP53", "GENEX"])))
    assert (df.all_corrected <= df.naive).all()
    assert (df.scan_corrected <= df.naive).all()


def test_replication_same_signal_replicates_and_noise_does_not():
    muts_a, clin_a = toy_cohort(seed=1)
    muts_b, clin_b = toy_cohort(seed=2)
    df = explorer.policies(explorer.to_frame(explorer.explore(muts_a, clin_a, ["TP53"])))
    df = explorer.replicate(df, muts_b, clin_b)
    row = df[(df.gene == "TP53") & (df.outcome == "basal") & (df.subgroup == "all")].iloc[0]
    assert row.testable and row.replicated

    # opposite direction must not count as replicated
    df2 = df.copy()
    df2["effect"] = -df2["effect"]
    df2 = explorer.replicate(df2, muts_b, clin_b)
    r2 = df2[(df2.gene == "TP53") & (df2.outcome == "basal") & (df2.subgroup == "all")].iloc[0]
    assert not r2.replicated


def test_replication_gene_missing_in_second_cohort_is_untestable():
    muts_a, clin_a = toy_cohort(seed=1)
    muts_b, clin_b = toy_cohort(seed=2)
    df = explorer.to_frame(explorer.explore(muts_a, clin_a, ["GENEX"]))
    df = explorer.replicate(df, muts_b.drop(columns=["GENEX"]), clin_b)
    assert not df.testable.any() and not df.replicated.any()
