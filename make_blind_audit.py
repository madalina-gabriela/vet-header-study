#!/usr/bin/env python3
"""
Blind label audit (PREREGISTRATION.md, Amendment 1).

Samples patients that neither the header nor the models flag (header species equals the folder for
every image, and both M2 and M0 out-of-fold patient predictions agree with the folder label), and
writes DICOM copies with every species-bearing or free-text field removed, renamed B01..Bnn.
The reviewer gets only the case folders and the sheet; the key is written next to, not inside, them.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
from pydicom.uid import generate_uid

from label_matrix import load_patient_probs

SCRIPT_DIR = Path(__file__).resolve().parent
FOLDER_SPECIES = {"Catei": "Dog", "Pisici": "Cat"}
REMOVE_KEYWORDS = [
    "OtherPatientIDs", "OtherPatientIDsSequence", "PatientBirthName", "PatientSpeciesDescription",
    "PatientSpeciesCodeSequence", "PatientBreedDescription", "PatientBreedCodeSequence",
    "BreedRegistrationSequence", "PatientWeight", "PatientSex", "PatientAge", "PatientSize",
    "StudyDescription", "SeriesDescription", "ProtocolName", "BodyPartExamined", "ImageComments",
    "RequestedProcedureDescription", "PerformedProcedureStepDescription", "AdmittingDiagnosesDescription",
    "PatientComments", "AdditionalPatientHistory", "ResponsiblePerson", "ResponsibleOrganization",
]
SPECIES_WORDS = re.compile(r"\b(cat|dog|feline|canine|pisic\w*|c[aâ]ine|c[aâ]ini|c[aă]tel\w*)\b", re.IGNORECASE)
NEW_UID_KEYWORDS = ["SOPInstanceUID", "SeriesInstanceUID", "ReferencedSOPInstanceUID"]
DROP_UID_KEYWORDS = ["InstanceCreatorUID", "FrameOfReferenceUID", "IrradiationEventUID"]


def deidentify(ds: pydicom.Dataset, case_id: str, study_uid: str) -> None:
    ds.remove_private_tags()
    for kw in REMOVE_KEYWORDS + DROP_UID_KEYWORDS:
        if kw in ds:
            delattr(ds, kw)
    for elem in list(ds.iterall()):
        if elem.VR in ("DA", "TM", "DT"):
            elem.value = ""
    ds.PatientName = case_id
    ds.PatientID = case_id
    ds.StudyInstanceUID = study_uid
    new_sop = generate_uid()
    for kw in NEW_UID_KEYWORDS:
        if kw in ds:
            setattr(ds, kw, new_sop if "SOP" in kw else generate_uid())
    for item in ds.get("ReferencedImageSequence", []):
        item.ReferencedSOPInstanceUID = new_sop
    ds.file_meta.MediaStorageSOPInstanceUID = new_sop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anon_root", type=Path, default=Path("/home/miorga/Doctorat/vet_dataset_anon"))
    ap.add_argument("--mapping_file", type=Path, default=Path("/home/miorga/Doctorat/private/anon_dicom_mapping.json"))
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--out_dir", type=Path, default=Path("/home/miorga/Doctorat/private/blind_audit"))
    ap.add_argument("--per_species", type=int, default=18)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--rebuild_from_key", action="store_true",
                    help="Rewrite the case files for the sample already recorded in the key (no new draw).")
    args = ap.parse_args()

    if "private" not in args.out_dir.resolve().parts:
        raise SystemExit("Refusing to write outside a 'private' folder.")
    key_path = args.out_dir.parent / "blind_audit_KEY_do_not_share.csv"
    if args.rebuild_from_key:
        if not key_path.exists():
            raise SystemExit(f"No key at {key_path}.")
        shutil.rmtree(args.out_dir, ignore_errors=True)
    elif args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} is not empty; the sample is drawn once.")

    mapping = json.loads(args.mapping_file.read_text(encoding="utf-8"))
    files_by_patient = defaultdict(list)
    for f in mapping["files"]:
        files_by_patient[str(Path(f["anon_path"]).parent)].append(f["anon_path"])

    pool = defaultdict(list)
    if args.rebuild_from_key:
        sample = [(r["patient"], r["folder_species"]) for r in csv.DictReader(key_path.open(encoding="utf-8"))]
    else:
        preds = {m: load_patient_probs(args.cv_dir / f"{m}_adjudicated")[0] for m in ("M2", "M0")}
        for patient in sorted(preds["M2"]):
            species = FOLDER_SPECIES[patient.split("/")[0]]
            header = {str(getattr(pydicom.dcmread(str(args.anon_root / p), stop_before_pixels=True, force=True),
                                  "OtherPatientIDs", "")).strip() for p in files_by_patient[patient]}
            if header != {species}:
                continue
            is_cat = species == "Cat"
            if all((preds[m][patient] >= 0.5) == is_cat for m in preds):
                pool[species].append(patient)

        rng = np.random.default_rng(args.seed)
        sample = []
        for species in ("Cat", "Dog"):
            chosen = rng.choice(pool[species], size=args.per_species, replace=False)
            sample += [(str(p), species) for p in chosen]
        order = rng.permutation(len(sample))
        sample = [sample[i] for i in order]

    cases_dir = args.out_dir / "cases"
    key_rows, sheet_rows, leaks = [], [], []
    for i, (patient, species) in enumerate(sample, 1):
        case_id = f"B{i:02d}"
        (cases_dir / case_id).mkdir(parents=True)
        study_uid = generate_uid()
        for j, rel in enumerate(sorted(files_by_patient[patient]), 1):
            ds = pydicom.dcmread(str(args.anon_root / rel), force=True)
            deidentify(ds, case_id, study_uid)
            for elem in ds.iterall():
                if elem.VR in ("LO", "SH", "ST", "LT", "UT", "PN", "CS") and SPECIES_WORDS.search(str(elem.value)):
                    leaks.append(f"{case_id}: {elem.keyword} = {elem.value!r}")
            ds.save_as(str(cases_dir / case_id / f"{case_id}_{j:02d}.dcm"))
        n_images = len(files_by_patient[patient])
        key_rows.append({"case_id": case_id, "patient": patient, "folder_species": species, "n_images": n_images})
        sheet_rows.append({"case_id": case_id, "n_images": n_images, "reviewer_species": "", "confidence": "", "notes": ""})

    with (args.out_dir / "audit_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sheet_rows[0]))
        w.writeheader()
        w.writerows(sheet_rows)
    (args.out_dir / "INSTRUCTIONS.txt").write_text(
        "Open the DICOM images in cases/Bxx. Judge from the images only.\n"
        "reviewer_species: Dog, Cat, Other, or Cannot decide.\n"
        "  Use 'Cannot decide' whenever the images do not allow a species call\n"
        "  (for example a single distal limb, or anatomy too limited or too young to tell).\n"
        "confidence (for Dog/Cat/Other): high, moderate, or low.\n"
        "notes: optional, e.g. the anatomical features used.\n"
        "Do not consult the clinical record, the archive, or any result file before finishing all cases.\n",
        encoding="utf-8",
    )
    if not args.rebuild_from_key:
        with key_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(key_rows[0]))
            w.writeheader()
            w.writerows(key_rows)
        print(f"pool: {len(pool['Cat'])} cat, {len(pool['Dog'])} dog patients; sampled {len(sample)}")
    print(f"images written: {sum(r['n_images'] for r in key_rows)}; key -> {key_path}")
    print("species words left in headers:", leaks or "none")


if __name__ == "__main__":
    main()
