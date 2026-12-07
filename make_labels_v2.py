#!/usr/bin/env python3
"""
Labels v2 (PREREGISTRATION.md, Amendment 6): adjudicated labels updated with the blind-audit outcome.

Writes one row per patient (pseudonymous key only) with the v2 label and how it was established.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import pydicom

from label_matrix import load_patient_probs

SCRIPT_DIR = Path(__file__).resolve().parent
PRIVATE = Path("private")  # local only; I do not publish the reverse map or the audit key
FOLDER_SPECIES = {"Catei": "Dog", "Pisici": "Cat"}
LABEL = {"dog": 0, "cat": 1}


def flagged(run_dir: Path) -> set[str]:
    p, lab = load_patient_probs(run_dir)
    return {k for k in p if (p[k] >= 0.5) != lab[k]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--anon_root", type=Path, default=Path("vet_dataset_anon"))
    ap.add_argument("--mapping_file", type=Path, default=PRIVATE / "anon_dicom_mapping.json")
    ap.add_argument("--audit_key", type=Path, default=PRIVATE / "blind_audit_KEY_do_not_share.csv")
    ap.add_argument("--audit_answers", type=Path, default=PRIVATE / "blind_audit_responses_frozen_2026-11-25.csv")
    ap.add_argument("--readjudication", type=Path, default=PRIVATE / "blind_audit_readjudication_sheet.csv")
    ap.add_argument("--out", type=Path, default=SCRIPT_DIR / "outputs" / "labels" / "labels_v2.csv")
    args = ap.parse_args()

    v1 = load_patient_probs(args.cv_dir / "M2_adjudicated")[1]
    folder = load_patient_probs(args.cv_dir / "M2_folder")[1]

    mapping = json.loads(args.mapping_file.read_text(encoding="utf-8"))
    header = defaultdict(set)
    for f in mapping["files"]:
        ds = pydicom.dcmread(str(args.anon_root / f["anon_path"]), stop_before_pixels=True, force=True)
        header[str(Path(f["anon_path"]).parent)].add(str(getattr(ds, "OtherPatientIDs", "")).strip())
    concordant = {k for k in header if header[k] == {FOLDER_SPECIES[k.split("/")[0]]}}

    key = {r["case_id"]: r for r in csv.DictReader(args.audit_key.open(encoding="utf-8"))}
    answers = {r["case_id"]: r["reviewer_species"].strip().lower() for r in csv.DictReader(args.audit_answers.open(encoding="utf-8"))}
    final = {r["case_id"]: r["final_species"].strip().lower() for r in csv.DictReader(args.readjudication.open(encoding="utf-8"))}
    audited = {r["patient"]: c for c, r in key.items()}

    adj_flagged = (flagged(args.cv_dir / "M2_adjudicated") | flagged(args.cv_dir / "M0_adjudicated")) & concordant

    rows, changes = [], 0
    for patient in sorted(folder):
        if patient not in v1:
            rows.append({"patient": patient, "label_v2": "", "source": "adjudicated indeterminate (excluded)"})
            continue
        label, source = v1[patient], "folder (header concordant)"
        if patient not in concordant:
            source = "adjudicated (header discordant)"
        if patient in audited:
            case = audited[patient]
            if case in final:
                new = LABEL[final[case]]
                changes += int(new != label)
                label, source = new, "blind audit, re-examined with clinical record"
            elif answers[case] == "cannot decide":
                source = "blind audit: cannot decide (folder label kept)"
            else:
                source = "blind audit: agrees with folder"
        elif patient in adj_flagged:
            source = "unverified: flagged by adjudicated-label models, not reviewed"
        rows.append({"patient": patient, "label_v2": label, "source": source})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["patient", "label_v2", "source"])
        w.writeheader()
        w.writerows(rows)
    counts = defaultdict(int)
    for r in rows:
        counts[r["source"]] += 1
    print(f"{len(rows)} patients; label changes from v1: {changes}")
    for s, n in sorted(counts.items()):
        print(f"  {n:4d}  {s}")


if __name__ == "__main__":
    main()
