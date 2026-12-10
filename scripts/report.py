"""Build site/index.html from results/. Every number on the page is read from results files."""
import html
import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SITE = ROOT / "site"

POLICY_NAMES = {
    "naive": "Every test at p &lt; 0.05",
    "scan_corrected": "FDR on the first scan only, follow-ups at p &lt; 0.05",
    "all_corrected": "FDR across every test the loop ran",
}
KIND_NAMES = {"subtype": "Breast cancer subtype", "other_trait": "Age, nodes, size, stage",
              "survival": "Overall survival"}


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def finding_rows(df, n=12):
    rows = []
    for _, r in df.head(n).iterrows():
        direction = "higher" if r.effect > 0 else "lower"
        what = ("risk of death" if r.outcome == "survival" else f"share {r.outcome.replace('_', ' ')}")
        rows.append([html.escape(r.gene), html.escape(r.subgroup.replace("_", " ")),
                     f"{what} {direction} when mutated", f"{r.p:.1e}",
                     "n/a" if pd.isna(r.rep_p) else f"{r.rep_p:.2g}",
                     "yes" if r.replicated else "no"])
    return rows


def main():
    s = json.loads((RESULTS / "summary.json").read_text())
    df = pd.read_csv(RESULTS / "tcga_tests.csv")
    cal = json.loads((RESULTS / "calibration.json").read_text())
    real, null, rev, d = s["tcga_to_metabric"], s["null_tcga"], s["metabric_to_tcga"], s["data"]
    nv = real["naive"]

    policy_rows = []
    for pol, name in POLICY_NAMES.items():
        r, n = real[pol], null[pol]
        policy_rows.append([name, r["findings"], f"{n['mean_findings']:.1f}",
                            f"{r['replicated']} of {r['testable_in_replication']} "
                            f"({pct(r['replicated'], r['testable_in_replication'])})",
                            f"{n['total_replicated']} of {n['total_testable']} "
                            f"({pct(n['total_replicated'], n['total_testable'])})"])

    kind_rows = []
    for k, name in KIND_NAMES.items():
        r = nv["by_outcome_kind"].get(k, {"findings": 0, "testable": 0, "replicated": 0})
        nk = null["naive"]["mean_findings_by_outcome_kind"][k]
        kind_rows.append([name, r["findings"], f"{nk:.1f}",
                          f"{r['replicated']} of {r['testable']} ({pct(r['replicated'], r['testable'])})"])

    round_rows = []
    for rnd, name in (("1", "Round 1: first scan, everyone"), ("2", "Round 2: subgroup follow-ups")):
        r = nv["by_round"].get(rnd, {"findings": 0, "testable": 0, "replicated": 0})
        round_rows.append([name, real["tests_by_round"].get(rnd, 0), r["findings"],
                           f"{null['naive']['mean_findings_by_round'][rnd]:.1f}",
                           f"{r['replicated']} of {r['testable']} ({pct(r['replicated'], r['testable'])})"])

    found = df[df.naive].sort_values("p")
    surv = found[found.outcome == "survival"]
    failed = found[~found.replicated & found.testable]

    rev_rows = [[POLICY_NAMES[p], rev[p]["findings"],
                 f"{rev[p]['replicated']} of {rev[p]['testable_in_replication']} "
                 f"({pct(rev[p]['replicated'], rev[p]['testable_in_replication'])})"] for p in POLICY_NAMES]

    policy_table = table(["Rule", "Findings (real data)", "Findings per shuffled run (all false)",
                          "Replicated in METABRIC", "Shuffled-data findings that 'replicated'"], policy_rows)
    cal_table = table(["Tests on shuffled data", "Tests", "p &lt; 0.05 (expect 5%)", "p &lt; 0.01 (expect 1%)", "p &lt; 0.001 (expect 0.1%)"],
       [[name, v["tests"], f"{100 * v['below_0.05']:.1f}%", f"{100 * v['below_0.01']:.1f}%", f"{100 * v['below_0.001']:.2f}%"]
        for name, v in [("Round 1, yes/no traits (Fisher)", cal["round1_by_test_type"]["Fisher (yes/no trait)"]),
                        ("Round 1, survival (log-rank)", cal["round1_by_test_type"]["log-rank (survival)"]),
                        ("Round 2, yes/no traits (Fisher)", cal["round2_by_test_type"]["Fisher (yes/no trait)"]),
                        ("Round 2, survival (log-rank)", cal["round2_by_test_type"]["log-rank (survival)"])]])

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>replicheck: do an analysis loop's findings replicate?</title>
<style>
body {{ font: 16px/1.55 system-ui, -apple-system, Segoe UI, sans-serif; color: #1d1d1f; max-width: 920px; margin: 2rem auto; padding: 0 1rem; }}
h1 {{ font-size: 1.7rem; margin-bottom: .2rem; }} h2 {{ margin-top: 2.2rem; font-size: 1.25rem; }}
.sub {{ color: #555; margin-top: 0; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: .8rem; margin: 1.4rem 0; }}
.card {{ border: 1px solid #ddd; border-radius: 10px; padding: .8rem 1rem; }}
.card b {{ display: block; font-size: 1.6rem; }}
table {{ border-collapse: collapse; width: 100%; margin: .8rem 0; font-size: .92rem; }}
th, td {{ border-bottom: 1px solid #e3e3e3; padding: .4rem .5rem; text-align: left; vertical-align: top; }}
th {{ background: #f6f6f6; }}
.note {{ color: #555; font-size: .9rem; }}
code {{ background: #f3f3f3; padding: 0 .25rem; border-radius: 4px; }}
</style></head><body>
<h1>Do an analysis loop's findings replicate?</h1>
<p class="sub">A small automated explorer tested gene mutations against clinical traits in TCGA breast cancer
({d['tcga_patients']:,} patients), followed up its leads in subgroups, and then every finding was re-tested in
METABRIC ({d['metabric_patients']:,} patients). Real public data from cBioPortal. Run {s['run_date']}.</p>

<div class="cards">
<div class="card"><b>{real['tests_run']}</b>tests the loop ran ({d['n_genes']} genes &times; {len(d['outcomes'])} outcomes, then follow-ups)</div>
<div class="card"><b>{nv['findings']}</b>"findings" at p &lt; 0.05</div>
<div class="card"><b>{null['naive']['mean_findings']:.0f}</b>findings per run on shuffled data, where every finding is false (mean of {null['runs']} runs)</div>
<div class="card"><b>{pct(nv['replicated'], nv['testable_in_replication'])}</b>of p &lt; 0.05 findings replicated in METABRIC</div>
</div>

<h2>1. Three ways to decide what counts as a finding</h2>
{policy_table}
<p class="note">FDR = Benjamini-Hochberg false discovery rate correction at q = {d['fdr_q']}. Replicated = p &lt; 0.05 in METABRIC with the same direction of effect.
Shuffled runs: the clinical records were shuffled across TCGA patients, which breaks every real gene-trait link but keeps everything else.</p>

<h2>2. Survival findings rarely replicate</h2>
{table(["Outcome type", "Findings at p &lt; 0.05", "Per shuffled run", "Replicated"], kind_rows)}
<p>Subtype findings are mostly known biology (TP53 with basal tumors, PIK3CA and CDH1 with luminal A) and replicate well.
Survival findings are a different story. Every survival finding the loop made at p &lt; 0.05:</p>
{table(["Gene", "Subgroup", "Claim", "TCGA p", "METABRIC p", "Replicated"], finding_rows(surv, 50))}

<h2>3. Follow-ups multiply findings</h2>
{table(["Round", "Tests", "Findings at p &lt; 0.05", "Per shuffled run", "Replicated"], round_rows)}
<p class="note">Correcting only the first scan still leaves every follow-up judged at p &lt; 0.05, which is why the middle rule above still makes about
{null['scan_corrected']['mean_findings']:.0f} findings per shuffled run.</p>

<h2>4. Why correction is not enough on shuffled data</h2>
<p>With FDR correction across every test, shuffled runs should almost never produce a finding (about 5% of runs at most).
Here {pct(null['all_corrected']['share_of_runs_with_any_finding'] * 1000, 1000)} of shuffled runs still made at least one, and
{null['all_corrected']['total_by_outcome_kind']['survival']['findings']} of {null['all_corrected']['total_findings']} of those false findings were survival claims.
A check of p-values from {cal['runs']} more shuffled runs shows two causes:</p>
{cal_table}
<ul>
<li><b>Follow-ups lean small even on noise.</b> The loop only digs into a subgroup after the first scan already looked promising, so the subgroup tests share the same lucky patients.</li>
<li><b>The survival test's tail is too optimistic here.</b> TCGA has short follow-up and few deaths, and most genes are mutated in only a few dozen patients. The standard log-rank p-value assumes large groups, so very small p-values show up more often than they should.</li>
</ul>

<h2>5. Strong findings that did not replicate</h2>
{table(["Gene", "Subgroup", "Claim", "TCGA p", "METABRIC p", "Replicated"], finding_rows(failed, 12))}

<h2>6. The other direction</h2>
<p>Same loop, discovering in METABRIC and replicating in TCGA (smaller, so less power to replicate):</p>
{table(["Rule", "Findings", "Replicated in TCGA"], rev_rows)}

<h2>Limitations</h2>
<ul>
<li>The explorer is a fixed set of rules, not a language model. It copies the shape of an automated loop (scan, then chase leads in subgroups), not any specific system.</li>
<li>Replication is a strict test, not ground truth. TCGA and METABRIC differ: whole-exome vs a 173-gene panel, follow-up length (survival was cut at 10 years in both), and how stage, nodes and tumor size were recorded.</li>
<li>Shuffled-data findings can still "replicate" by luck when the gene has a real link in METABRIC and the random direction happens to match. That is why the false replication rate is above 2.5%.</li>
<li>Only genes mutated in at least 2% of patients in both cohorts ({d['n_genes']} genes), and 9 outcomes.</li>
</ul>
<p class="note">Code and data steps: <code>scripts/fetch_data.py</code>, <code>scripts/run.py</code>, <code>scripts/calibration.py</code>, <code>scripts/report.py</code>. Full run took {s['runtime_seconds']:.0f} seconds on a laptop.
Data: cBioPortal, {html.escape(d['discovery'])}; {html.escape(d['replication'])}. No patient-level data is stored on this page.</p>
</body></html>
"""
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {SITE / 'index.html'}")


if __name__ == "__main__":
    main()
