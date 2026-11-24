#!/usr/bin/env python3
"""
List patients whose header species (OtherPatientIDs) disagrees with the archive folder,
as a sheet for blinded veterinary adjudication.

The sheet contains source paths (identifying), so it is written to the private folder only.
It deliberately contains no model outputs; cases are shuffled so order carries no hint.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import pydicom

FOLDER_SPECIES = {"Catei": "Dog", "Pisici": "Cat"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anon_root", type=Path, default=Path("/home/miorga/Doctorat/vet_dataset_anon"))
    p.add_argument("--mapping_file", type=Path, default=Path("/home/miorga/Doctorat/private/anon_dicom_mapping.json"))
    p.add_argument("--out", type=Path, default=Path("/home/miorga/Doctorat/private/adjudication_sheet.csv"))
    p.add_argument("--seed", type=int, default=20261124)
    args = p.parse_args()

    if "private" not in args.out.resolve().parts:
        raise SystemExit("Refusing to write identifying paths outside a 'private' folder.")

    mapping = json.loads(args.mapping_file.read_text(encoding="utf-8"))
    patients = defaultdict(list)
    for f in mapping["files"]:
        patients[f["patient_key_source"]].append(f)

    cases = []
    for patient_key, files in patients.items():
        folder_species = FOLDER_SPECIES[patient_key.split("/")[0]]
        header, descriptions, dates = set(), set(), set()
        for f in files:
            ds = pydicom.dcmread(str(args.anon_root / f["anon_path"]), stop_before_pixels=True, force=True)
            header.add(str(getattr(ds, "OtherPatientIDs", "")).strip())
            descriptions.add(str(getattr(ds, "BodyPartExamined", "")).strip())
            dates.add(str(getattr(ds, "StudyDate", "")).strip())
        if header == {folder_species}:
            continue
        cases.append(
            {
                "source_folder": str(Path(files[0]["source_path"]).parent),
                "n_images": len(files),
                "folder_species": folder_species,
                "header_species": " / ".join(sorted(header)),
                "body_parts": "; ".join(sorted(descriptions)),
                "study_dates": "; ".join(sorted(dates)),
                "adjudicated_species": "",
                "basis": "",
                "notes": "",
            }
        )

    random.Random(args.seed).shuffle(cases)
    for i, c in enumerate(cases, 1):
        c["case_id"] = f"A{i:02d}"

    cols = ["case_id", "source_folder", "n_images", "folder_species", "header_species",
            "body_parts", "study_dates", "adjudicated_species", "basis", "notes"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(cases)

    instructions = args.out.with_name("adjudication_instructions.txt")
    instructions.write_text(
        "For each case, open the DICOM images in source_folder and the clinical record.\n"
        "adjudicated_species: Dog, Cat, Other, or Indeterminate.\n"
        "basis: images, record, or both.\n"
        "Do not consult any model predictions or result files before finishing all cases.\n",
        encoding="utf-8",
    )
    print(f"{len(cases)} cases -> {args.out}")


if __name__ == "__main__":
    main()
