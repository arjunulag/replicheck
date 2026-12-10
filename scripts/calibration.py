"""Why does the fully corrected loop still make findings on shuffled data?

On shuffled data every p-value from a first-round test should be uniform:
5% below 0.05, 1% below 0.01, 0.1% below 0.001. This script collects the p-values
from N shuffled runs and checks that, split by test type and by how many mutated
patients were in the test. It also checks round-2 follow-ups, which are only run
after a first-round p < 0.10, so they are expected to lean small.

Usage: python scripts/calibration.py [--runs 50] [--seed 1]
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from replicheck import data, explorer  # noqa: E402


def rates(p):
    p = np.asarray(p)
    return {"tests": int(len(p)),
            "below_0.05": round(float((p < 0.05).mean()), 4),
            "below_0.01": round(float((p < 0.01).mean()), 4),
            "below_0.001": round(float((p < 0.001).mean()), 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    tm, tc = data.load_cohort("tcga")
    mm, _ = data.load_cohort("metabric")
    genes = data.shared_genes(tm, mm, 0.02)
    rng = np.random.default_rng(args.seed)
    frames = []
    for i in range(args.runs):
        perm = rng.permutation(len(tc))
        shuffled = tc.iloc[perm].copy()
        shuffled.index = tc.index
        df = explorer.to_frame(explorer.explore(tm, shuffled, genes))
        df["run"] = i
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["test_type"] = np.where(df.outcome == "survival", "log-rank (survival)", "Fisher (yes/no trait)")
    df["mutated_bin"] = pd.cut(df.n_mutated, [0, 14, 29, 59, 10_000],
                               labels=["5-14", "15-29", "30-59", "60+"])

    out = {"runs": args.runs, "expected": {"below_0.05": 0.05, "below_0.01": 0.01, "below_0.001": 0.001}}
    r1 = df[df["round"] == 1]
    r2 = df[df["round"] == 2]
    out["round1_by_test_type"] = {k: rates(g.p) for k, g in r1.groupby("test_type")}
    out["round1_survival_by_mutated"] = {
        str(k): rates(g.p) for k, g in r1[r1.outcome == "survival"].groupby("mutated_bin", observed=True)}
    out["round2_by_test_type"] = {k: rates(g.p) for k, g in r2.groupby("test_type")}
    out["round2_survival_by_mutated"] = {
        str(k): rates(g.p) for k, g in r2[r2.outcome == "survival"].groupby("mutated_bin", observed=True)}
    smallest = df.sort_values("p").head(10)
    out["smallest_null_p_values"] = smallest[["round", "gene", "outcome", "subgroup", "n", "n_mutated", "p"]] \
        .to_dict(orient="records")
    (ROOT / "results" / "calibration.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
