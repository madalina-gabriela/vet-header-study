#!/usr/bin/env python3
"""
Test 1 — DICOM header audit on the de-identified cohort.

For each field: how often it is present (image and patient level), how often it is
internally inconsistent within a patient, and how often it contradicts the folder label.
Outputs aggregate counts only (no identifiers).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List

import pydicom

from dataset_characteristics import categorize_region, parse_projection

FOLDER_SPECIES = {"Catei": "Dog", "Pisici": "Cat"}
CAT_BREEDS = {"British Shorthair"}
MIXED_LABEL = "Mixed / common (no breed specified)"
CAT_WEIGHT_IMPLAUSIBLE_KG = 10.0
# Pelvis is already part of "Extremity / joint" in categorize_region.
REGION_GROUPS = {
    "Extremity / joint": "Limbs",
    "Spine (lumbar/cervical)": "Spine",
    "Tail": "Spine",
    "Thorax": "Trunk",
    "Thorax (special procedure)": "Trunk",
    "Abdomen": "Trunk",
    "Skull / dental": "Skull",
}


def _s(ds: pydicom.Dataset, key: str) -> str:
    v = getattr(ds, key, None)
    return "" if v is None else str(v).strip()


def load_rows(root: Path) -> List[Dict[str, str]]:
    rows = []
    for path in sorted(root.rglob("im_*")):
        species_dir, patient, image = path.relative_to(root).parts
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        desc = _s(ds, "StudyDescription") or _s(ds, "SeriesDescription") or _s(ds, "BodyPartExamined")
        rows.append(
            {
                "patient": patient,
                "image": image,
                "folder_species": FOLDER_SPECIES[species_dir],
                "std_species": _s(ds, "PatientSpeciesDescription")
                or ("seq" if getattr(ds, "PatientSpeciesCodeSequence", None) else ""),
                "hdr_species": _s(ds, "OtherPatientIDs"),
                "breed": _s(ds, "PatientBirthName"),
                "body_part": _s(ds, "BodyPartExamined"),
                "region": REGION_GROUPS.get(categorize_region(desc), "") if desc else "",
                "view_position": _s(ds, "ViewPosition"),
                "projection": parse_projection(desc),
                "laterality": _s(ds, "ImageLaterality"),
                "weight": _s(ds, "PatientWeight"),
                "sex": _s(ds, "PatientSex"),
                "study_date": _s(ds, "StudyDate"),
                "kvp": _s(ds, "KVP"),
                "exposure_uas": _s(ds, "ExposureInuAs"),
                "protocol": _s(ds, "ProtocolName"),
                "patient_position": _s(ds, "PatientPosition"),
                "pixel_spacing": _s(ds, "ImagerPixelSpacing"),
            }
        )
    return rows


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else "—"


def audit(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    n_img = len(rows)
    by_patient: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_patient[r["patient"]].append(r)
    n_pat = len(by_patient)

    def img_count(pred: Callable[[Dict[str, str]], bool]) -> int:
        return sum(1 for r in rows if pred(r))

    def pat_any(pred: Callable[[Dict[str, str]], bool]) -> int:
        return sum(1 for imgs in by_patient.values() if any(pred(r) for r in imgs))

    def pat_inconsistent(key: str) -> int:
        return sum(1 for imgs in by_patient.values() if len({r[key] for r in imgs if r[key]}) > 1)

    def weight_f(r: Dict[str, str]) -> float:
        try:
            return float(r["weight"])
        except ValueError:
            return 0.0

    hdr_disagrees = lambda r: bool(r["hdr_species"]) and r["hdr_species"] != r["folder_species"]
    named_breed = lambda r: bool(r["breed"]) and r["breed"] != MIXED_LABEL
    breed_other_species = lambda r: named_breed(r) and (
        (r["breed"] in CAT_BREEDS) != (r["folder_species"] == "Cat")
    )
    view_not_projection = lambda r: r["view_position"] in ("L", "R")

    table = [
        ("Species, standard fields (Patient Species Description / Code Sequence)",
         pct(img_count(lambda r: bool(r["std_species"])), n_img),
         pct(pat_any(lambda r: bool(r["std_species"])), n_pat), "—", "—"),
        ("Species, non-standard field (OtherPatientIDs)",
         pct(img_count(lambda r: bool(r["hdr_species"])), n_img),
         pct(pat_any(lambda r: bool(r["hdr_species"])), n_pat),
         pct(pat_inconsistent("hdr_species"), n_pat),
         f"images {pct(img_count(hdr_disagrees), n_img)}; patients {pct(pat_any(hdr_disagrees), n_pat)}"),
        ("Breed, named (PatientBirthName, allow-listed)",
         pct(img_count(named_breed), n_img),
         pct(pat_any(named_breed), n_pat),
         pct(pat_inconsistent("breed"), n_pat),
         f"breed of the other species: images {pct(img_count(breed_other_species), n_img)}"),
        ("Breed, mixed / common",
         pct(img_count(lambda r: r["breed"] == MIXED_LABEL), n_img),
         pct(pat_any(lambda r: r["breed"] == MIXED_LABEL), n_pat), "—", "—"),
        ("Breed, empty, placeholder, or non-breed text (removed)",
         pct(img_count(lambda r: not r["breed"]), n_img),
         pct(pat_any(lambda r: not r["breed"]), n_pat), "—", "—"),
        ("Body Part Examined (free text)",
         pct(img_count(lambda r: bool(r["body_part"])), n_img),
         pct(pat_any(lambda r: bool(r["body_part"])), n_pat), "—", "—"),
        ("Region parsed from description text (limbs / spine / trunk / skull)",
         pct(img_count(lambda r: bool(r["region"])), n_img),
         pct(pat_any(lambda r: bool(r["region"])), n_pat), "—",
         "images: " + ", ".join(f"{g.lower()} {img_count(lambda r, g=g: r['region'] == g)}"
                                for g in ("Limbs", "Spine", "Trunk", "Skull"))
         + f"; unmappable {pct(img_count(lambda r: not r['region']), n_img)}"),
        ("Projection (ViewPosition)",
         pct(img_count(lambda r: bool(r["view_position"])), n_img),
         pct(pat_any(lambda r: bool(r["view_position"])), n_pat), "—",
         f"holds L/R instead of a projection: {pct(img_count(view_not_projection), img_count(lambda r: bool(r['view_position'])))}"),
        ("Projection parsed from description text",
         pct(img_count(lambda r: r["projection"] not in ("unspecified", "other / unspecified")), n_img),
         "—", "—", "—"),
        ("Laterality (ImageLaterality)",
         pct(img_count(lambda r: r["laterality"] not in ("", "U")), n_img),
         "—", "—", f"value 'U' (unknown): {pct(img_count(lambda r: r['laterality'] == 'U'), n_img)}"),
        ("Body weight (PatientWeight)",
         pct(img_count(lambda r: weight_f(r) > 0), n_img),
         pct(pat_any(lambda r: weight_f(r) > 0), n_pat),
         pct(pat_inconsistent("weight"), n_pat),
         f"cats > {CAT_WEIGHT_IMPLAUSIBLE_KG:g} kg: images "
         f"{pct(img_count(lambda r: r['folder_species'] == 'Cat' and weight_f(r) > CAT_WEIGHT_IMPLAUSIBLE_KG), img_count(lambda r: r['folder_species'] == 'Cat'))}"),
        ("Sex (PatientSex)",
         pct(img_count(lambda r: bool(r["sex"])), n_img),
         pct(pat_any(lambda r: bool(r["sex"])), n_pat),
         pct(pat_inconsistent("sex"), n_pat), "—"),
        ("Study date (StudyDate)",
         pct(img_count(lambda r: len(r["study_date"]) >= 8), n_img),
         pct(pat_any(lambda r: len(r["study_date"]) >= 8), n_pat),
         f"patients with >1 date: {pct(pat_inconsistent('study_date'), n_pat)}", "—"),
        ("Acquisition: kVp / ExposureInuAs / ProtocolName",
         f"{pct(img_count(lambda r: bool(r['kvp'])), n_img)} / {pct(img_count(lambda r: bool(r['exposure_uas'])), n_img)} / "
         f"{pct(img_count(lambda r: bool(r['protocol'])), n_img)}",
         "—", "—", "—"),
        ("Constant across cohort: PatientPosition / pixel spacing",
         f"{sorted({r['patient_position'] for r in rows})} / {sorted({r['pixel_spacing'] for r in rows})}",
         "—", "—", "uninformative; not modelled"),
    ]
    header = ("Field", "Present, images", "Present, patients", "Inconsistent within patient", "Contradicts folder / implausible")
    return [dict(zip(header, row)) for row in table]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", type=Path, default=Path("/home/miorga/Doctorat/vet_dataset_anon"))
    p.add_argument("--out_dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "header_audit")
    args = p.parse_args()

    rows = load_rows(args.data_root)
    table = audit(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cols = list(table[0].keys())
    with (args.out_dir / "header_audit_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(table)

    n_pat = len({r["patient"] for r in rows})
    md = [f"**Table — DICOM header audit** ({len(rows)} images, {n_pat} patients; species reference = archive folder)", ""]
    md.append("| " + " | ".join(cols) + " |")
    md.append("|" + "---|" * len(cols))
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in table]
    (args.out_dir / "header_audit_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (args.out_dir / "header_audit_table.json").write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
