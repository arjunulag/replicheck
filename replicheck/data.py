"""Turn the raw cBioPortal downloads into one table per cohort.

One row per sequenced patient. Columns:
- one boolean column per gene: did this patient's tumor have a protein-changing mutation?
- the same clinical traits in both cohorts, coded the same way (NaN = unknown)
- os_months / os_event: overall survival, cut at 10 years in both cohorts
"""
import json
import pathlib
import re

import numpy as np
import pandas as pd

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"

# Mutation types that change the protein. Silent and "Splice_Region" calls are left out.
PROTEIN_CHANGING = {
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
    "Splice_Site", "In_Frame_Del", "In_Frame_Ins", "Nonstop_Mutation", "Translation_Start_Site",
}

# Yes/no traits the explorer can test. Survival is handled separately.
TRAITS = ["basal", "luminal_a", "luminal_b", "her2_enriched", "under_50", "node_positive",
          "tumor_over_2cm", "stage_3_or_4"]
SUBTYPE_TRAITS = ["basal", "luminal_a", "luminal_b", "her2_enriched"]
SURVIVAL_CAP_MONTHS = 120.0


def _load(name):
    return json.loads((RAW / name).read_text())


def _wide(records, id_field):
    rows = {}
    for r in records:
        rows.setdefault(r[id_field], {})[r["clinicalAttributeId"]] = r["value"]
    return pd.DataFrame.from_dict(rows, orient="index")


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _subtype_columns(subtype):
    out = pd.DataFrame(index=subtype.index)
    known = subtype.notna() & (subtype != "NC")
    for col, label in [("basal", "Basal"), ("luminal_a", "LumA"), ("luminal_b", "LumB"),
                       ("her2_enriched", "Her2")]:
        out[col] = np.where(known, (subtype == label).astype(float), np.nan)
    return out


def _survival(months, status):
    months = _num(months)
    died = status.astype(str).str.startswith("1:")
    died = died.where(status.notna())
    # Cut follow-up at 10 years so both cohorts measure the same window.
    over = months > SURVIVAL_CAP_MONTHS
    event = died.astype(float).where(~over, 0.0)
    months = months.clip(upper=SURVIVAL_CAP_MONTHS)
    return months, event


def mutation_matrix(cohort, patients, genes=None):
    muts = _load(f"{cohort}_mutations.json")
    rows = [(m["patientId"], m["gene"]["hugoGeneSymbol"]) for m in muts
            if m["mutationType"] in PROTEIN_CHANGING]
    df = pd.DataFrame(rows, columns=["patient", "gene"]).drop_duplicates()
    if genes is None:
        genes = sorted(df.gene.unique())
    mat = pd.DataFrame(False, index=patients, columns=genes)
    for patient, gene in df.itertuples(index=False):
        if patient in mat.index and gene in mat.columns:
            mat.at[patient, gene] = True
    return mat


def _sequenced_patients(cohort):
    sequenced = set(_load(f"{cohort}_sequenced_samples.json"))
    samples = _load(f"{cohort}_samples.json")
    return sorted({s["patientId"] for s in samples if s["sampleId"] in sequenced})


def tcga_clinical():
    pat = _wide(_load("tcga_clinical_patient.json"), "patientId")
    out = _subtype_columns(pat["SUBTYPE"].str.replace("BRCA_", "", regex=False))
    age = _num(pat["AGE"])
    out["under_50"] = (age < 50).astype(float).where(age.notna())
    n = pat["PATH_N_STAGE"]
    out["node_positive"] = np.where(n.isna() | (n == "NX"), np.nan, (~n.fillna("").str.startswith("N0")).astype(float))
    t = pat["PATH_T_STAGE"]
    out["tumor_over_2cm"] = np.where(t.isna() | (t == "TX"), np.nan, (~t.fillna("").str.startswith("T1")).astype(float))
    stage = pat["AJCC_PATHOLOGIC_TUMOR_STAGE"].fillna("")
    roman = stage.str.extract(r"^STAGE (IV|III|II|I)[ABC]?$")[0]
    out["stage_3_or_4"] = roman.map({"I": 0.0, "II": 0.0, "III": 1.0, "IV": 1.0})
    out["os_months"], out["os_event"] = _survival(pat["OS_MONTHS"], pat["OS_STATUS"])
    return out


def metabric_clinical():
    pat = _wide(_load("metabric_clinical_patient.json"), "patientId")
    smp = _wide(_load("metabric_clinical_sample.json"), "patientId")
    out = _subtype_columns(pat["CLAUDIN_SUBTYPE"])
    age = _num(pat["AGE_AT_DIAGNOSIS"])
    out["under_50"] = (age < 50).astype(float).where(age.notna())
    nodes = _num(pat["LYMPH_NODES_EXAMINED_POSITIVE"])
    out["node_positive"] = (nodes > 0).astype(float).where(nodes.notna())
    size = _num(smp["TUMOR_SIZE"]).reindex(out.index)
    out["tumor_over_2cm"] = (size > 20).astype(float).where(size.notna())
    stage = _num(smp["TUMOR_STAGE"]).reindex(out.index)
    out["stage_3_or_4"] = np.where(stage.isna() | (stage == 0), np.nan, (stage >= 3).astype(float))
    out["os_months"], out["os_event"] = _survival(pat["OS_MONTHS"], pat["OS_STATUS"])
    return out


def load_cohort(cohort, genes=None):
    """Return (mutations, clinical) for one cohort, restricted to sequenced patients."""
    patients = _sequenced_patients(cohort)
    clinical = (tcga_clinical if cohort == "tcga" else metabric_clinical)()
    patients = [p for p in patients if p in clinical.index]
    clinical = clinical.loc[patients]
    muts = mutation_matrix(cohort, patients, genes)
    return muts, clinical


def shared_genes(tcga_muts, metabric_muts, min_frac=0.02):
    """Genes mutated in at least min_frac of patients in BOTH cohorts."""
    a = tcga_muts.mean()
    b = metabric_muts.mean()
    common = sorted(set(a.index) & set(b.index))
    return [g for g in common if a[g] >= min_frac and b[g] >= min_frac]
