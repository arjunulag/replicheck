# replicheck

A small automated analysis loop that hunts for gene-trait links in breast cancer, plus a check of how many of its "findings" hold up in a second cohort.

## Why I built this

My research has been on cancer genomics (HRD detection and mutational signatures), and I kept running into the same worry: if you test enough things, something always comes out significant. Tools that run analyses automatically make this worse, because they can run hundreds of tests and then chase the most promising ones. I wanted to see it with real data. How many of a loop's findings replicate in a different set of patients? And how many does it make when there is nothing real to find?

## What it does

- Runs a rule-based "explorer" on TCGA breast cancer (1,066 sequenced patients). It tests each of 43 commonly mutated genes against 8 yes/no clinical traits (subtype, age under 50, lymph nodes, tumor size, stage) and overall survival.
- Follows up its leads: anything with p < 0.10 gets re-tested inside subgroups (each subtype, younger vs. older, node-negative vs. node-positive).
- Re-tests every finding in METABRIC (2,433 patients), a separate breast cancer cohort.
- Runs the same loop 200 times on shuffled data, where the clinical records are shuffled across patients. Every finding there is false by construction.
- Compares three rules for what counts as a finding: p < 0.05 for everything, a false discovery rate (FDR) correction on the first scan only, and an FDR correction across every test the loop ran.

## How it works

1. `scripts/fetch_data.py` downloads mutations and clinical data for both cohorts from the cBioPortal API.
2. `replicheck/data.py` codes the same traits the same way in both cohorts. Survival is cut at 10 years in both.
3. `replicheck/explorer.py` runs the two-round loop and records every test (Fisher exact test for yes/no traits, log-rank test for survival).
4. `scripts/run.py` runs discovery, replication, the 200 shuffled runs and the reverse direction (METABRIC to TCGA).
5. `scripts/calibration.py` checks whether p-values on shuffled data are as uniform as they should be.
6. `scripts/report.py` builds `site/index.html` from the files in `results/`.

## Results

All numbers are from `results/summary.json` and `results/calibration.json` (run 2026-12-09).

| Rule | Findings | Replicated in METABRIC | Findings per shuffled run |
|---|---|---|---|
| p < 0.05 for every test | 197 | 93 (47%) | 45.8 |
| FDR on the first scan, follow-ups at p < 0.05 | 158 | 76 (48%) | 30.6 |
| FDR across every test | 77 | 58 (75%) | 0.8 |

- The loop ran 815 tests: 387 in the first scan and 428 follow-ups.
- Subtype findings replicate best (79 of 141). Most are known biology, like TP53 with basal tumors and PIK3CA and CDH1 with luminal A.
- Survival findings mostly don't: 18 at p < 0.05, 1 replicated. On shuffled data the loop makes 8.7 survival findings per run on average.
- The surprise: even with FDR correction across every test, 39% of shuffled runs still produced at least one finding. That should be about 5% at most. 136 of the 169 false findings were survival claims.
- The calibration check explains it. Follow-up tests on shuffled data come out below p < 0.05 about 19-23% of the time, because the loop only follows up leads that already looked good. And first-scan survival tests come out below p < 0.001 in 0.33% of tests, about 3 times the expected 0.1%. TCGA has short follow-up (median 27 months) and 138 deaths, and most genes are mutated in only a few dozen patients, which is where the log-rank test's large-sample p-value gets too optimistic.
- In the reverse direction (discover in METABRIC, replicate in the smaller TCGA cohort), 92 of 277 testable p < 0.05 findings replicated (33%).

## Limitations

- The explorer is a fixed set of rules, not a language model. It copies the shape of an automated loop (scan, then chase leads), not any specific system.
- Replication is a strict check, not the truth. The cohorts differ in sequencing (whole exome vs. a 173-gene panel), follow-up length, treatment era and how stage, nodes and tumor size were recorded. A real effect can fail to replicate, and TCGA has no claudin-low subtype label.
- Shuffled-data findings can "replicate" by luck when the gene has a real link in METABRIC and the random direction matches. That happened for about 10% of them.
- Only 43 genes (mutated in at least 2% of patients in both cohorts) and 9 outcomes.
- I did not fix the survival p-values. A permutation-based log-rank test would be the next step.
- Everything ran on my laptop. The full run takes about 7 minutes.

## How to run it

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # on Mac/Linux: .venv/bin/pip
.venv/Scripts/python scripts/fetch_data.py         # about 40 MB into data/raw/
.venv/Scripts/python scripts/run.py --null 200
.venv/Scripts/python scripts/calibration.py --runs 50
.venv/Scripts/python scripts/report.py
.venv/Scripts/python -m pytest                     # 12 tests
```

## Data and privacy

Both cohorts are public, de-identified datasets from [cBioPortal](https://www.cbioportal.org/): TCGA Breast Invasive Carcinoma (PanCancer Atlas) and METABRIC. The raw downloads stay in `data/`, which is not committed. The results files hold only per-test statistics, not patient-level data.
