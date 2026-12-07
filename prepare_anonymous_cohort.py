#!/usr/bin/env python3
"""
Build a de-identified working copy of vet_dataset for analysis (tests 1–6).

- **Never modifies** --source (default: vet_dataset).
- Writes --dest with anonymized folder names (pt_*/im_*) and scrubbed DICOM headers.
- Stores a **local-only** reverse map (--mapping_file, default outside git).

After run, point new pipelines to --dest as --data_root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pydicom
from pydicom.dataset import Dataset

from dataset_utils import (
    LABEL_CAT,
    LABEL_DOG,
    anonymize_split_path,
    build_patient_records,
    is_dicom_file,
    split_to_json_dict,
    stratified_split_by_patient,
)
from dataset_characteristics import normalize_breed

# Tags to clear or replace (basic de-ident; keep acquisition + clinical description fields).
CLEAR_TAGS = (
    "PatientName",
    "OtherPatientNames",
    "PatientID",
    "IssuerOfPatientID",
    "PatientBirthDate",
    "PatientMotherBirthName",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "PatientComments",
    "OtherPatientIDsSequence",
    "AccessionNumber",
    "StudyID",
    "RequestingPhysician",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "OperatorsName",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "MedicalAlerts",
    "StationName",
    "DeviceSerialNumber",
    "SoftwareVersions",
)

# PatientBirthName holds breed for most studies but owner/person names for some, so only
# allow-listed breed spellings survive; everything else is blanked.
BREED_ALLOWLIST = {
    "amstaff": "American Staffordshire Terrier",
    "beagle": "Beagle",
    "bichon frise": "Bichon Frise",
    "bichon maltes": "Maltese",
    "bichon maltese": "Maltese",
    "brac german cu pãr sârmos": "German Wirehaired Pointer",
    "fox terrier": "Fox Terrier",
    "husky siberiano": "Siberian Husky",
    "husky arctic": "Siberian Husky",
    "labrador retriever": "Labrador Retriever",
    "metis huski": "Husky cross",
    "ogar polsky": "Polish Greyhound",
    "pinscher": "Pinscher",
    "rottweiller": "Rottweiler",
    "schnauzer gigante": "Giant Schnauzer",
    "teckel - varietatea cu par neted sau scurt": "Dachshund (smooth)",
    "british shorthair": "British Shorthair",
    "caniche": "Poodle",
    "ciobanesc": "Shepherd dog",
}
MIXED_LABEL = "Mixed / common (no breed specified)"


def safe_breed(raw: str) -> str:
    norm = normalize_breed(raw)
    if norm == MIXED_LABEL:
        return MIXED_LABEL
    return BREED_ALLOWLIST.get(norm.strip().lower(), "")


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def anonym_rel_path(data_root: Path, dcm_path: Path) -> str:
    rel = dcm_path.resolve().relative_to(data_root.resolve()).as_posix()
    return anonymize_split_path(rel)


def scrub_dataset(ds: Dataset, anon_patient_id: str, breed_normalized: str) -> None:
    for tag in CLEAR_TAGS:
        if hasattr(ds, tag):
            if tag in ("PatientBirthDate",):
                continue
            try:
                delattr(ds, tag)
            except Exception:
                setattr(ds, tag, "")

    ds.PatientID = anon_patient_id
    ds.PatientName = anon_patient_id
    ds.PatientBirthName = breed_normalized[:64]


def main() -> None:
    p = argparse.ArgumentParser(description="Create de-identified DICOM working copy.")
    # The reverse map is written under private/ and is not committed.
    p.add_argument("--source", type=Path, default=Path("vet_dataset"))
    p.add_argument("--dest", type=Path, default=Path("vet_dataset_anon"))
    p.add_argument(
        "--mapping_file",
        type=Path,
        default=Path("private/anon_dicom_mapping.json"),
    )
    p.add_argument("--cats_dir", default="Pisici")
    p.add_argument("--dogs_dir", default="Catei")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Remove dest if it exists.")
    args = p.parse_args()

    source = args.source.resolve()
    dest = args.dest.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)

    if dest.exists():
        if not args.overwrite and any(dest.iterdir()):
            raise FileExistsError(f"{dest} exists; pass --overwrite to rebuild.")
        if args.overwrite and not args.dry_run:
            shutil.rmtree(dest)

    records = build_patient_records(source, cats_dir=args.cats_dir, dogs_dir=args.dogs_dir)
    mapping: Dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_root": str(source),
        "dest_root": str(dest),
        "warning": "LOCAL ONLY — contains reversible paths; do not commit or publish.",
        "files": [],
    }

    n_copied = 0
    for rec in records:
        anon_patient_id = f"pt_{sha16(rec.patient_key)}"
        breed_raw = ""
        if rec.image_paths:
            try:
                ds0 = pydicom.dcmread(str(rec.image_paths[0]), stop_before_pixels=True, force=True)
                breed_raw = safe_breed(
                    str(getattr(ds0, "PatientBirthName", "") or getattr(ds0, "OtherPatientNames", "") or "")
                )
            except Exception:
                breed_raw = ""

        for src_path in rec.image_paths:
            anon_rel = anonym_rel_path(source, src_path)
            out_path = dest / anon_rel
            if args.dry_run:
                n_copied += 1
                continue

            out_path.parent.mkdir(parents=True, exist_ok=True)
            ds = pydicom.dcmread(str(src_path), force=True)
            scrub_dataset(ds, anon_patient_id, breed_raw)
            ds.save_as(str(out_path), write_like_original=False)
            n_copied += 1
            mapping["files"].append(
                {
                    "anon_path": anon_rel,
                    "source_path": str(src_path.resolve()),
                    "label": rec.label,
                    "patient_key_source": rec.patient_key,
                }
            )

    if args.dry_run:
        print(f"DRY RUN: would copy {n_copied} DICOM instances -> {dest}")
        return

    # Fixed split JSON on anonymized paths (same patient grouping).
    samples = []
    for rec in records:
        for src_path in rec.image_paths:
            samples.append((dest / anonym_rel_path(source, src_path), rec.label))
    splits = stratified_split_by_patient(records=records, seed=42, test_size=0.15, val_size=0.15)
    # Re-encode split paths to dest-relative anonymized paths
    def remap_split(entries: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
        out: List[Tuple[str, int]] = []
        for path_str, y in entries:
            p = Path(path_str)
            if p.is_absolute():
                rel = p.relative_to(source).as_posix()
            else:
                rel = str(path_str).replace("\\", "/")
            out.append((anonymize_split_path(rel), int(y)))
        return out

    from dataset_utils import Split

    anon_split = Split(
        train=remap_split(splits.train),
        val=remap_split(splits.val),
        test=remap_split(splits.test),
        split_level="patient",
        patients=splits.patients,
    )
    split_payload = split_to_json_dict(anon_split, data_root=dest, anonymize_paths=True)
    split_out = dest / "splits_patient_seed42.json"
    split_out.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    args.mapping_file.parent.mkdir(parents=True, exist_ok=True)
    args.mapping_file.write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    meta = {
        "n_instances": n_copied,
        "n_patients": len(records),
        "split_file": str(split_out),
        "mapping_file": str(args.mapping_file),
        "note": "Use vet_dataset_anon as --data_root for all new analyses.",
    }
    (dest / "ANON_COHORT_README.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Copied and de-identified {n_copied} files -> {dest}")
    print(f"Mapping (private): {args.mapping_file}")
    print(f"Split: {split_out}")


if __name__ == "__main__":
    main()