#!/usr/bin/env python3
"""
OCR every DICOM image at native resolution to find burned-in text.

Each image is windowed to 8 bits and read in overlapping native-resolution tiles, so small markers
are not lost to downscaling. Needs rapidocr-onnxruntime (installed outside the training environment,
e.g. `pip install --target .ocr_pkgs ...` and PYTHONPATH=.ocr_pkgs).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pydicom
from rapidocr_onnxruntime import RapidOCR


def to_uint8(ds: pydicom.Dataset) -> np.ndarray:
    a = ds.pixel_array.astype(np.float32)
    lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        a = 1 - a
    return (a * 255).astype(np.uint8)


def tiles(img: np.ndarray, size: int, overlap: int):
    h, w = img.shape
    step = size - overlap
    for y in range(0, max(h - overlap, 1), step):
        for x in range(0, max(w - overlap, 1), step):
            yield x, y, img[y:y + size, x:x + size]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", type=Path, nargs="+", help="Folders searched recursively for .dcm files.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tile", type=int, default=960)
    ap.add_argument("--overlap", type=int, default=120)
    ap.add_argument("--min_score", type=float, default=0.5)
    args = ap.parse_args()

    ocr = RapidOCR()
    files = sorted(f for root in args.roots for f in root.rglob("*.dcm"))
    rows = []
    for i, f in enumerate(files, 1):
        name = f"{f.parent.name}/{f.name}"
        img = to_uint8(pydicom.dcmread(str(f)))
        for variant, im in (("as_is", img), ("inverted", 255 - img)):
            for x, y, t in tiles(im, args.tile, args.overlap):
                result, _ = ocr(np.stack([t] * 3, axis=-1))
                for box, text, score in result or []:
                    if float(score) >= args.min_score:
                        bx = [int(p[0]) + x for p in box]
                        by = [int(p[1]) + y for p in box]
                        rows.append({"file": name, "variant": variant, "text": text,
                                     "score": round(float(score), 3), "x0": min(bx), "y0": min(by),
                                     "x1": max(bx), "y1": max(by)})
        print(f"{i}/{len(files)} {name}: {sum(r['file'] == name for r in rows)} detections", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "variant", "text", "score", "x0", "y0", "x1", "y1"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(files)} images, {len(rows)} detections, {len({r['file'] for r in rows})} images with text -> {args.out}")


if __name__ == "__main__":
    main()
