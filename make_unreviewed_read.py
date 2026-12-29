#!/usr/bin/env python3
"""
Blind reading of the unreviewed animals (PREREGISTRATION.md, Amendment 8, item 1).

Selects animals whose folder and station field agree, whose out-of-fold prediction from at least
one adjudicated-label network disagrees with the folder, and who were not in the blind audit.
The selection must contain exactly 7 animals. They are mixed in random order with 14 animals
already read in the blind audit. DICOM copies are de-identified as in make_blind_audit.py and
renamed R01–R21. The reader sees only the case folders and the sheet. The key stays in private/.
This script prints counts only.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
from pydicom.uid import generate_uid

from label_matrix import load_patient_probs
from make_blind_audit import FOLDER_SPECIES, SPECIES_WORDS, deidentify

SCRIPT_DIR = Path(__file__).resolve().parent
N_UNREVIEWED = 7
N_ALREADY_READ = 14
SEED = 20261229


def resolve_existing(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise SystemExit(f"{label} not found.")


def header_species(anon_root: Path, paths: list[str]) -> set[str]:
    return {
        str(getattr(pydicom.dcmread(str(anon_root / rel), stop_before_pixels=True, force=True),
                    "OtherPatientIDs", "")).strip()
        for rel in paths
    }


def disagrees_with_folder(prob: float, patient: str) -> bool:
    folder_is_cat = FOLDER_SPECIES[patient.split("/")[0]] == "Cat"
    return (prob >= 0.5) != folder_is_cat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anon_root", type=Path, default=None)
    ap.add_argument("--mapping_file", type=Path, default=None)
    ap.add_argument("--audit_key", type=Path, default=None)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "private" / "unreviewed_read")
    ap.add_argument("--public_sheet", type=Path,
                    default=SCRIPT_DIR / "outputs" / "unreviewed_read" / "reading_sheet.csv")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    anon_root = args.anon_root or resolve_existing(
        [Path("vet_dataset_anon"), SCRIPT_DIR.parent / "vet_dataset_anon"], "anonymized DICOM root")
    mapping_file = args.mapping_file or resolve_existing(
        [SCRIPT_DIR / "private" / "anon_dicom_mapping.json",
         SCRIPT_DIR.parent / "private" / "anon_dicom_mapping.json"], "mapping file")
    audit_key = args.audit_key or resolve_existing(
        [SCRIPT_DIR / "private" / "blind_audit_KEY_do_not_share.csv",
         SCRIPT_DIR.parent / "private" / "blind_audit_KEY_do_not_share.csv"], "audit key")

    if "private" not in args.out_dir.resolve().parts:
        raise SystemExit("Refusing to write the cases outside a 'private' folder.")
    key_path = args.out_dir.parent / "unreviewed_read_KEY_do_not_share.csv"
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} is not empty; the mix is drawn once.")
    if key_path.exists():
        raise SystemExit(f"{key_path} already exists; the mix is drawn once.")

    mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
    files_by_patient: dict[str, list[str]] = defaultdict(list)
    for item in mapping["files"]:
        files_by_patient[str(Path(item["anon_path"]).parent)].append(item["anon_path"])

    preds = {m: load_patient_probs(args.cv_dir / f"{m}_adjudicated")[0] for m in ("M2", "M0")}
    audited = {r["patient"] for r in csv.DictReader(audit_key.open(encoding="utf-8"))}
    if len(audited) != 49:
        raise SystemExit(f"Audit key has {len(audited)} animals, expected 49.")

    unreviewed = []
    for patient in sorted(preds["M2"]):
        folder = FOLDER_SPECIES[patient.split("/")[0]]
        if header_species(anon_root, files_by_patient[patient]) != {folder}:
            continue
        flagged = any(disagrees_with_folder(preds[m][patient], patient) for m in preds)
        if flagged and patient not in audited:
            unreviewed.append(patient)
    if len(unreviewed) != N_UNREVIEWED:
        raise SystemExit(f"Selection gave {len(unreviewed)} animals, expected {N_UNREVIEWED}.")

    already = sorted(audited)
    rng = np.random.default_rng(args.seed)
    decoys = [str(p) for p in rng.choice(already, size=N_ALREADY_READ, replace=False)]
    mixed = [{"patient": p, "role": "unreviewed"} for p in unreviewed]
    mixed += [{"patient": p, "role": "already_read"} for p in decoys]
    order = rng.permutation(len(mixed))
    sample = [mixed[i] for i in order]

    cases_dir = args.out_dir / "cases"
    key_rows, sheet_rows, public_rows = [], [], []
    leak_count = 0
    for i, entry in enumerate(sample, 1):
        patient = entry["patient"]
        case_id = f"R{i:02d}"
        (cases_dir / case_id).mkdir(parents=True)
        study_uid = generate_uid()
        for j, rel in enumerate(sorted(files_by_patient[patient]), 1):
            ds = pydicom.dcmread(str(anon_root / rel), force=True)
            deidentify(ds, case_id, study_uid)
            for elem in ds.iterall():
                if elem.VR in ("LO", "SH", "ST", "LT", "UT", "PN", "CS") and SPECIES_WORDS.search(str(elem.value)):
                    leak_count += 1
            ds.save_as(str(cases_dir / case_id / f"{case_id}_{j:02d}.dcm"))
        n_images = len(files_by_patient[patient])
        key_rows.append({
            "case_id": case_id,
            "patient": patient,
            "folder_species": FOLDER_SPECIES[patient.split("/")[0]],
            "n_images": n_images,
            "role": entry["role"],
        })
        sheet_rows.append({"case_id": case_id, "n_images": n_images,
                           "reviewer_species": "", "confidence": "", "reason": ""})
        public_rows.append({"case_id": case_id, "reviewer_species": "", "confidence": "", "reason": ""})

    if leak_count:
        shutil.rmtree(args.out_dir, ignore_errors=True)
        raise SystemExit(f"Species words left in {leak_count} header field(s); package not kept.")

    with (args.out_dir / "reading_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(sheet_rows[0]))
        writer.writeheader()
        writer.writerows(sheet_rows)
    (args.out_dir / "INSTRUCTIONS.txt").write_text(
        "Open the DICOM images in cases/Rxx. Judge from the images only.\n"
        "reviewer_species: Dog, Cat, or Cannot decide.\n"
        "  Use Cannot decide whenever the images do not allow a species call.\n"
        "confidence: high, moderate, or low. Leave blank for Cannot decide.\n"
        "reason: the anatomical features used, or why the species cannot be decided.\n"
        "Do not open the key, the clinical record, the archive, or any result file\n"
        "until the completed answers have been saved and committed.\n",
        encoding="utf-8",
    )
    with key_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(key_rows[0]))
        writer.writeheader()
        writer.writerows(key_rows)

    args.public_sheet.parent.mkdir(parents=True, exist_ok=True)
    with args.public_sheet.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(public_rows[0]))
        writer.writeheader()
        writer.writerows(public_rows)

    print(f"unreviewed selected: {N_UNREVIEWED}")
    print(f"already read, mixed in: {N_ALREADY_READ}")
    print(f"cases written: {len(sample)}")
    print(f"images written: {sum(int(r['n_images']) for r in key_rows)}")
    print(f"cases: {args.out_dir / 'cases'}")
    print(f"sheet: {args.out_dir / 'reading_sheet.csv'}")
    print(f"repository sheet, codes only: {args.public_sheet}")
    print("species words left in headers: none")


if __name__ == "__main__":
    main()
