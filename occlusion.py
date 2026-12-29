#!/usr/bin/env python3
"""
Occlusion masks (PREREGISTRATION.md, Amendment 8, item 8).

The body is the bright region of the preprocessed 8-bit radiograph. The threshold is half
the Otsu value. The outer 20 pixels and uniformly bright bands attached to the border are
ignored. Every component larger than 1% of the image is kept, holes are filled, and the
mask is dilated by about 2% of the image side. This stage writes the mask check only.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from dicom_preprocess import CACHE_VERSION, dicom_to_uint8

SCRIPT_DIR = Path(__file__).resolve().parent
CHECK_N = 20
CHECK_SEED = 42
EDGE_MARGIN = 20
MIN_COMPONENT_FRACTION = 0.01
DILATE_FRACTION = 0.02
BRIGHT_BAND_MEAN = 200.0
BRIGHT_BAND_STD = 25.0


def cached_uint8(dcm: Path, cache_dir: Path) -> np.ndarray:
    key = f"{CACHE_VERSION}:default:{dcm}"
    path = cache_dir / f"{hashlib.sha1(key.encode('utf-8')).hexdigest()}.npy"  # nosec
    return np.load(str(path)) if path.exists() else dicom_to_uint8(dcm)


def _uniform_bright(line: np.ndarray) -> bool:
    return float(line.mean()) >= BRIGHT_BAND_MEAN and float(line.std()) <= BRIGHT_BAND_STD


def ignored_border(image: np.ndarray) -> np.ndarray:
    """Outer margin, plus uniformly bright rows or columns attached to an edge."""
    h, w = image.shape
    ignore = np.zeros((h, w), dtype=bool)
    margin = min(EDGE_MARGIN, h // 4, w // 4)
    ignore[:margin] = True
    ignore[-margin:] = True
    ignore[:, :margin] = True
    ignore[:, -margin:] = True
    row = 0
    while row < h and _uniform_bright(image[row]):
        ignore[row] = True
        row += 1
    row = h - 1
    while row >= 0 and _uniform_bright(image[row]):
        ignore[row] = True
        row -= 1
    col = 0
    while col < w and _uniform_bright(image[:, col]):
        ignore[:, col] = True
        col += 1
    col = w - 1
    while col >= 0 and _uniform_bright(image[:, col]):
        ignore[:, col] = True
        col -= 1
    return ignore


def body_mask(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Half-Otsu body mask. Returns the mask and the threshold used."""
    otsu, _ = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = float(otsu) / 2.0
    foreground = (image >= threshold) & ~ignored_border(image)
    labeled, n_labels = ndimage.label(foreground)
    keep = np.zeros(image.shape, dtype=bool)
    if n_labels:
        counts = np.bincount(labeled.ravel())
        min_area = MIN_COMPONENT_FRACTION * image.size
        for lab in range(1, n_labels + 1):
            if counts[lab] > min_area:
                keep |= labeled == lab
    keep = ndimage.binary_fill_holes(keep)
    radius = max(1, int(round(DILATE_FRACTION * max(image.shape))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    keep = cv2.dilate(keep.astype(np.uint8), kernel).astype(bool)
    return keep, threshold


def cohort_images(cv_dir: Path) -> list[str]:
    images = []
    for path in sorted(glob.glob(str(cv_dir / "M2_adjudicated" / "fold_*" / "oof_images.csv"))):
        with open(path, encoding="utf-8") as fh:
            images.extend(row["image"] for row in csv.DictReader(fh))
    return images


def preview(image: np.ndarray, mask: np.ndarray, max_side: int = 512) -> np.ndarray:
    scale = max_side / max(image.shape)
    size = (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale))))
    small = np.array(Image.fromarray(image, mode="L").resize(size, Image.BILINEAR))
    small_mask = np.array(Image.fromarray(mask.astype(np.uint8) * 255, mode="L").resize(size, Image.NEAREST)) > 127
    rgb = np.stack([small, small, small], axis=-1).astype(np.float32)
    edge = small_mask ^ ndimage.binary_erosion(small_mask)
    rgb[small_mask] = 0.65 * rgb[small_mask] + np.array([40, 140, 40], dtype=np.float32)
    rgb[edge] = (220, 40, 40)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anon_root", type=Path, default=Path("/home/miorga/Doctorat/vet_dataset_anon"))
    ap.add_argument("--cache_dir", type=Path, default=SCRIPT_DIR / "cache_dicom_uint8_anon")
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "occlusion")
    ap.add_argument("--seed", type=int, default=CHECK_SEED)
    args = ap.parse_args()

    images = cohort_images(args.cv_dir)
    if len(images) != 587:
        raise SystemExit(f"Expected 587 adjudicated images, found {len(images)}.")
    chosen = list(np.random.default_rng(args.seed).choice(images, size=CHECK_N, replace=False))

    fractions = []
    for rel in images:
        image = cached_uint8(args.anon_root / rel, args.cache_dir)
        mask, _ = body_mask(image)
        fractions.append(float(mask.mean()))
    fractions_arr = np.asarray(fractions)
    n_low = int((fractions_arr < 0.05).sum())
    n_high = int((fractions_arr > 0.90).sum())

    check_dir = args.out_dir / "mask_check"
    check_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    panels = []
    for i, rel in enumerate(chosen, 1):
        image = cached_uint8(args.anon_root / rel, args.cache_dir)
        mask, threshold = body_mask(image)
        coverage = float(mask.mean())
        panel = preview(image, mask)
        panels.append(panel)
        code = f"S{i:02d}"
        Image.fromarray(panel).save(check_dir / f"{code}.png")
        rows.append({
            "code": code,
            "image": rel,
            "threshold": f"{threshold:.1f}",
            "mask_fraction": f"{coverage:.4f}",
            "background_left": "yes" if bool((~mask).any()) else "no",
        })

    cols = 5
    rows_n = 4
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 3.1, rows_n * 3.3))
    for ax, panel, row in zip(axes.ravel(), panels, rows):
        ax.imshow(panel)
        ax.set_title(f"{row['code']}  {float(row['mask_fraction']):.0%}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out_dir / "mask_check_20.png", dpi=140)
    plt.close(fig)

    with (check_dir / "mask_check.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = (
        f"images in cohort: {len(images)}\n"
        f"mask fraction < 5%: {n_low}\n"
        f"mask fraction > 90%: {n_high}\n"
        f"mask fraction min/median/max: {fractions_arr.min():.4f} / {np.median(fractions_arr):.4f} / {fractions_arr.max():.4f}\n"
        f"masks checked: {CHECK_N}, seed {args.seed}\n"
    )
    (args.out_dir / "mask_coverage_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")
    print(f"wrote {check_dir} and {args.out_dir / 'mask_check_20.png'}")


if __name__ == "__main__":
    main()
