"""Download mutations and clinical data for two breast cancer cohorts from cBioPortal.

Discovery cohort:   TCGA breast cancer (PanCancer Atlas), whole-exome sequencing.
Replication cohort: METABRIC, targeted sequencing of a 173-gene panel.

Writes raw JSON to data/raw/. Run once; everything else reads from there.
"""
import json
import pathlib
import time

import requests

API = "https://www.cbioportal.org/api"
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

STUDIES = {
    "tcga": "brca_tcga_pan_can_atlas_2018",
    "metabric": "brca_metabric",
}


def get(path, **params):
    for attempt in range(4):
        r = requests.get(f"{API}{path}", params=params, timeout=120)
        if r.ok:
            return r.json()
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()


def post(path, body, **params):
    for attempt in range(4):
        r = requests.post(f"{API}{path}", json=body, params=params, timeout=300)
        if r.ok:
            return r.json()
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()


def save(name, obj):
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / name).write_text(json.dumps(obj))
    print(f"  wrote {name} ({len(obj)} records)")


def main():
    # METABRIC first: its panel defines which genes both cohorts can be compared on.
    for key, study in STUDIES.items():
        print(f"{key}: {study}")
        save(f"{key}_sequenced_samples.json", get(f"/sample-lists/{study}_sequenced/sample-ids"))
        save(f"{key}_clinical_patient.json",
             get(f"/studies/{study}/clinical-data", clinicalDataType="PATIENT", projection="SUMMARY"))
        save(f"{key}_clinical_sample.json",
             get(f"/studies/{study}/clinical-data", clinicalDataType="SAMPLE", projection="SUMMARY"))
        save(f"{key}_samples.json", get(f"/studies/{study}/samples", projection="SUMMARY"))

    print("metabric mutations")
    mb = post("/molecular-profiles/brca_metabric_mutations/mutations/fetch",
              {"sampleListId": "brca_metabric_sequenced"}, projection="DETAILED")
    save("metabric_mutations.json", mb)

    entrez = sorted({m["entrezGeneId"] for m in mb})
    print(f"tcga mutations for the {len(entrez)} genes seen in METABRIC")
    tc = post("/molecular-profiles/brca_tcga_pan_can_atlas_2018_mutations/mutations/fetch",
              {"sampleListId": "brca_tcga_pan_can_atlas_2018_sequenced", "entrezGeneIds": entrez},
              projection="DETAILED")
    save("tcga_mutations.json", tc)


if __name__ == "__main__":
    main()
