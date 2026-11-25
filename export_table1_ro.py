#!/usr/bin/env python3
"""Table 1 (Methods 2.1), Romanian, computed from the de-identified cohort; species = archive folder."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional

import pydicom
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

from dataset_characteristics import age_years
from header_audit import MIXED_LABEL, load_rows

GROUPS = (("Total", None), ("Câini", "Dog"), ("Pisici", "Cat"))
REGIONS = (("Limbs", "membre"), ("Spine", "coloană (incl. coadă)"), ("Trunk", "trunchi"), ("Skull", "craniu"))
PROJECTIONS = ("lateral", "ventrodorsal (VD)", "dorsoventral (DV)")


def num(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def med_range(values: List[float]) -> str:
    return f"{num(median(values))} ({num(min(values))}–{num(max(values))}), {len(values)}" if values else "—"


def first(values, pred=bool):
    return next((v for v in values if pred(v)), None)


def compute(root: Path) -> Dict[str, List[str]]:
    rows = load_rows(root)
    for r in rows:
        ds = pydicom.dcmread(str(root / ("Catei" if r["folder_species"] == "Dog" else "Pisici") / r["patient"] / r["image"]),
                             stop_before_pixels=True, force=True)
        r["age"] = age_years(r["study_date"], str(getattr(ds, "PatientBirthDate", "") or ""))
        r["bits"] = str(getattr(ds, "BitsStored", ""))
        r["matrix"] = f"{getattr(ds, 'Rows', '')} × {getattr(ds, 'Columns', '')}"
        r["lossy"] = str(getattr(ds, "LossyImageCompression", "") or "00")
        r["photometric"] = str(getattr(ds, "PhotometricInterpretation", ""))
        r["model"] = str(getattr(ds, "ManufacturerModelName", ""))

    out: Dict[str, List[str]] = defaultdict(list)
    for _, sp in GROUPS:
        rs = [r for r in rows if sp is None or r["folder_species"] == sp]
        pats: Dict[str, List[dict]] = defaultdict(list)
        for r in rs:
            pats[(r["folder_species"], r["patient"])].append(r)
        n_pat = len(pats)
        ipp = [len(v) for v in pats.values()]
        multi = sum(n > 1 for n in ipp)

        ages, weights = [], []
        for v in pats.values():
            by_date = sorted(v, key=lambda r: r["study_date"] or "99999999")
            a = first([r["age"] for r in by_date], lambda a: a is not None)
            w = first([r["weight"] for r in by_date], lambda s: s not in ("", "0") and float(s) > 0)
            if a is not None:
                ages.append(a)
            if w is not None:
                weights.append(float(w))

        sex = Counter()
        neutered = 0
        for v in pats.values():
            s = first([r["sex"] for r in v]) or ""
            sex[{"M": "M", "MC": "M", "F": "F", "FS": "F"}.get(s, "U")] += 1
            neutered += s in ("MC", "FS")

        reg_pat = Counter()
        for v in pats.values():
            for g in {r["region"] for r in v if r["region"]}:
                reg_pat[g] += 1
        reg_img = Counter(r["region"] for r in rs)
        region = "; ".join(f"{lab} {reg_pat[g]} / {reg_img[g]}" for g, lab in REGIONS)
        region += f"; nespecificat – / {reg_img['']}"

        proj = Counter(r["projection"] for r in rs)
        proj_vals = [proj[p] for p in PROJECTIONS]
        proj_vals.append(len(rs) - sum(proj_vals))

        breed = {}
        for k, v in pats.items():
            breed[k] = first([r["breed"] for r in v]) or ""
        named = Counter(b for b in breed.values() if b and b != MIXED_LABEL)
        mixed = sum(b == MIXED_LABEL for b in breed.values())
        missing = sum(not b for b in breed.values())

        out["Animale, n"].append(str(n_pat))
        out["Imagini, n"].append(str(len(rs)))
        out["Imagini per animal, mediană (interval)"].append(f"{num(median(ipp), 0)} ({min(ipp)}–{max(ipp)})")
        out["Animale cu mai mult de o imagine, n (%)"].append(f"{multi} ({num(100 * multi / n_pat)})")
        out["Vârstă la examinare, ani, mediană (interval), n animale"].append(med_range(ages))
        out["Sex, animale: mascul / femelă / necunoscut"].append(f"{sex['M']} / {sex['F']} / {sex['U']}")
        out["_neutered"].append(str(neutered))
        out["Greutate, kg, mediană (interval), n animale"].append(med_range(weights))
        out["Regiune (derivată), animale / imagini"].append(region)
        out["Proiecție (derivată), imagini: lateral / VD / DV / nespecificat"].append(" / ".join(map(str, proj_vals)))
        out["Rasă (animale): categorii denumite (animale) / comună / neînregistrată"].append(
            f"{len(named)} ({sum(named.values())}) / {mixed} / {missing}")
        out["_named_breeds"].append(json.dumps(dict(named.most_common()), ensure_ascii=False))

    eq = Counter((r["model"], r["matrix"], r["bits"], r["lossy"], r["photometric"]) for r in rows)
    out["_equipment"] = [json.dumps({" | ".join(k): v for k, v in eq.items()}, ensure_ascii=False)]
    return out


def shade(cell, fill: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


def write_docx(path: Path, data: Dict[str, List[str]], equipment: str, footnotes: List[str]) -> None:
    doc = Document()
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(10)
    cap = doc.add_paragraph()
    cap.add_run("Tabelul 1. ").bold = True
    cap.add_run("Caracteristicile cohortei (specia conform folderului de arhivă).")

    rows = [(k, v) for k, v in data.items() if not k.startswith("_")]
    table = doc.add_table(rows=len(rows) + 2, cols=4)
    table.style = "Table Grid"
    for i, h in enumerate(("Caracteristică", "Total", "Câini", "Pisici")):
        c = table.rows[0].cells[i]
        c.text = h
        shade(c, "E7E6E6")
        c.paragraphs[0].runs[0].bold = True
    for ri, (k, vals) in enumerate(rows, start=1):
        cells = table.rows[ri].cells
        cells[0].text = k
        for ci, v in enumerate(vals, start=1):
            cells[ci].text = v
    last = table.rows[-1].cells
    last[0].text = "Echipament, matrice, adâncime de biți, compresie, interpretare fotometrică"
    merged = last[1].merge(last[3])
    merged.text = equipment
    for row in table.rows:
        for ci, c in enumerate(row.cells):
            for p in c.paragraphs:
                if ci > 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    r.font.size = Pt(9)

    for fn in footnotes:
        p = doc.add_paragraph()
        r = p.add_run(fn)
        r.font.size = Pt(8)
    doc.save(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", type=Path, default=Path("/home/miorga/Doctorat/vet_dataset_anon"))
    p.add_argument("--out_dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "table1")
    args = p.parse_args()
    data = compute(args.data_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "table1_ro.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in data.items():
        print(k, "|", " | ".join(v))

    eq = json.loads(data["_equipment"][0])
    model, matrix, bits, lossy, photometric = next(iter(eq)).split(" | ")
    equipment = (f"un singur sistem de radiografie digitală (Intech-Thales Pixium 4343REc), {matrix}, {bits} biți, "
                 f"fără compresie cu pierderi, {photometric} ({sum(eq.values())}/{sum(eq.values())} imagini, 100%)")
    named_cat = ", ".join(json.loads(data["_named_breeds"][2]))
    footnotes = [
        "Specia corespunde folderului de arhivă (etichetele înainte de adjudecare). "
        "Vârsta și greutatea provin din PatientBirthDate, StudyDate și PatientWeight, la prima examinare a fiecărui animal; "
        "valorile lipsă sau neplauzibile (vârstă < 0 sau > 30 ani; greutate 0) sunt excluse; n = animale cu valoare disponibilă.",
        f"Sexul provine din PatientSex; masculii și femelele includ animalele castrate ({data['_neutered'][0]} cu cod MC); "
        "necunoscut = câmp gol.",
        "Regiunea și proiecția sunt derivate prin reguli din textul câmpurilor Body Part Examined, Study Description și Series Description. "
        "Regiune: animale cu cel puțin o imagine în clasă / imagini; un animal poate apărea în mai multe clase; "
        "membrele includ pelvisul, coloana include coada, trunchiul include toracele și abdomenul.",
        "Rasa provine din PatientBirthName, filtrată cu o listă de rase permise. Categorii denumite (animale) / rasă comună sau metis / "
        f"neînregistrată. În folderul de pisici, rasele denumite sunt: {named_cat}; două dintre ele sunt rase de câini "
        "și corespund animalelor cu specie discordantă între antet și folder.",
    ]
    write_docx(args.out_dir / "Tabel_1_cohorta.docx", data, equipment, footnotes)
    print(f"Wrote {args.out_dir / 'Tabel_1_cohorta.docx'}")


if __name__ == "__main__":
    main()
