"""Run the whole analysis and write results/.

1. Discovery: run the explorer on TCGA breast cancer.
2. Replication: re-run every test in METABRIC.
3. Null runs: shuffle which clinical record goes with which tumor in TCGA
   (so every gene-trait link is broken) and run the explorer again, N_NULL times.
   Anything it "finds" there is false by construction.
4. Reverse check: discover in METABRIC, replicate in TCGA.

Usage: python scripts/run.py [--null 200] [--seed 0]
"""
import argparse
import json
import pathlib
import platform
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from replicheck import data, explorer  # noqa: E402

RESULTS = ROOT / "results"
SUBTYPE = set(data.SUBTYPE_TRAITS)


def outcome_kind(o):
    if o in SUBTYPE:
        return "subtype"
    if o == "survival":
        return "survival"
    return "other_trait"


def summarize(df):
    out = {"tests_run": int(len(df)),
           "tests_by_round": {int(k): int(v) for k, v in df["round"].value_counts().sort_index().items()}}
    for pol in explorer.POLICIES:
        f = df[df[pol]]
        t = f[f.testable]
        block = {
            "findings": int(len(f)),
            "testable_in_replication": int(len(t)),
            "replicated": int(t.replicated.sum()),
            "replication_rate": round(float(t.replicated.mean()), 4) if len(t) else None,
            "by_round": {},
            "by_outcome_kind": {},
        }
        for r, g in f.groupby("round"):
            gt = g[g.testable]
            block["by_round"][int(r)] = {"findings": int(len(g)), "testable": int(len(gt)),
                                         "replicated": int(gt.replicated.sum())}
        for k, g in f.groupby(f.outcome.map(outcome_kind)):
            gt = g[g.testable]
            block["by_outcome_kind"][k] = {"findings": int(len(g)), "testable": int(len(gt)),
                                           "replicated": int(gt.replicated.sum())}
        out[pol] = block
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--null", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()

    tm, tc = data.load_cohort("tcga")
    mm, mc = data.load_cohort("metabric")
    genes = data.shared_genes(tm, mm, 0.02)
    print(f"TCGA {len(tc)} patients, METABRIC {len(mc)} patients, {len(genes)} genes")

    # 1-2. Discovery in TCGA, replication in METABRIC
    df = explorer.policies(explorer.to_frame(explorer.explore(tm, tc, genes)))
    cache = {}
    df = explorer.replicate(df, mm, mc, cache)
    df["outcome_kind"] = df.outcome.map(outcome_kind)
    df.to_csv(RESULTS / "tcga_tests.csv", index=False)
    real = summarize(df)
    print(json.dumps({p: {k: real[p][k] for k in ("findings", "testable_in_replication", "replicated")}
                      for p in explorer.POLICIES}, indent=1))

    # 3. Null runs
    rng = np.random.default_rng(args.seed)
    rows = []
    for i in range(args.null):
        perm = rng.permutation(len(tc))
        shuffled = tc.iloc[perm].copy()
        shuffled.index = tc.index
        nd = explorer.policies(explorer.to_frame(explorer.explore(tm, shuffled, genes)))
        nd = explorer.replicate(nd, mm, mc, cache)
        row = {"run": i, "tests_run": len(nd), "round2_tests": int((nd["round"] == 2).sum())}
        for pol in explorer.POLICIES:
            f = nd[nd[pol]]
            row[f"{pol}_findings"] = int(len(f))
            row[f"{pol}_testable"] = int(f.testable.sum())
            row[f"{pol}_replicated"] = int(f.replicated.sum())
            kinds = f.outcome.map(outcome_kind)
            for kind in ("subtype", "other_trait", "survival"):
                fk = f[kinds == kind]
                row[f"{pol}_{kind}_findings"] = int(len(fk))
                row[f"{pol}_{kind}_replicated"] = int(fk.replicated.sum())
            for r in (1, 2):
                row[f"{pol}_round{r}_findings"] = int((f["round"] == r).sum())
        rows.append(row)
        if (i + 1) % 20 == 0:
            print(f"  null run {i + 1}/{args.null}  ({time.time() - t0:.0f}s)")
    null = pd.DataFrame(rows)
    null.to_csv(RESULTS / "null_runs.csv", index=False)
    null_summary = {"runs": args.null, "mean_tests_run": round(float(null.tests_run.mean()), 1)}
    for pol in explorer.POLICIES:
        fnd = null[f"{pol}_findings"]
        null_summary[pol] = {
            "mean_findings": round(float(fnd.mean()), 2),
            "median_findings": float(fnd.median()),
            "max_findings": int(fnd.max()),
            "share_of_runs_with_any_finding": round(float((fnd > 0).mean()), 3),
            "total_findings": int(fnd.sum()),
            "total_testable": int(null[f"{pol}_testable"].sum()),
            "total_replicated": int(null[f"{pol}_replicated"].sum()),
            "mean_findings_by_outcome_kind": {
                k: round(float(null[f"{pol}_{k}_findings"].mean()), 2)
                for k in ("subtype", "other_trait", "survival")},
            "total_by_outcome_kind": {
                k: {"findings": int(null[f"{pol}_{k}_findings"].sum()),
                    "replicated": int(null[f"{pol}_{k}_replicated"].sum())}
                for k in ("subtype", "other_trait", "survival")},
            "mean_findings_by_round": {
                r: round(float(null[f"{pol}_round{r}_findings"].mean()), 2) for r in (1, 2)},
        }

    # 4. Reverse direction
    rev = explorer.policies(explorer.to_frame(explorer.explore(mm, mc, genes)))
    rev = explorer.replicate(rev, tm, tc)
    rev["outcome_kind"] = rev.outcome.map(outcome_kind)
    rev.to_csv(RESULTS / "metabric_tests.csv", index=False)
    reverse = summarize(rev)

    summary = {
        "run_date": time.strftime("%Y-%m-%d"),
        "runtime_seconds": round(time.time() - t0, 1),
        "python": platform.python_version(),
        "data": {
            "discovery": "TCGA breast cancer, PanCancer Atlas (cBioPortal brca_tcga_pan_can_atlas_2018)",
            "replication": "METABRIC (cBioPortal brca_metabric)",
            "tcga_patients": int(len(tc)),
            "metabric_patients": int(len(mc)),
            "genes": genes,
            "n_genes": len(genes),
            "outcomes": explorer.OUTCOMES,
            "lead_p": explorer.LEAD_P,
            "fdr_q": 0.05,
        },
        "tcga_to_metabric": real,
        "null_tcga": null_summary,
        "metabric_to_tcga": reverse,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(null_summary, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
