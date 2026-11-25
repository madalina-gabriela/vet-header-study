#!/usr/bin/env python3
"""
Test 6 (PREREGISTRATION.md, Test 6 and Amendment 5): image degradations.

Each fold's held-out images are degraded and scored with that fold's model(s). Degradations act on the
8-bit image produced by the standard preprocessing (VOI window, 1–99th percentile, MONOCHROME1 handled),
before the evaluation resize/crop, except the VOI fallback, which recomputes the 8-bit image from the
DICOM with min–max scaling. Runs whose folds are identical (M2 and M0 on the same labels) share one pass.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
import torch
from PIL import Image
from pydicom.pixel_data_handlers.util import apply_modality_lut

from dicom_preprocess import CACHE_VERSION, _apply_monochrome1_inversion, dicom_to_uint8
from gradcam import load_model_from_checkpoint
from label_matrix import auc
from transforms_vet import make_transforms

SCRIPT_DIR = Path(__file__).resolve().parent

CONDITIONS = (
    [("none", None)]
    + [("jpeg", q) for q in (90, 70, 50, 30, 10)]
    + [("noise", s) for s in (0.01, 0.02, 0.05, 0.1)]
    + [("downscale", f) for f in (2, 4, 8)]
    + [("crop_bottom", p) for p in (5, 10, 20)]
    + [("bit_depth", b) for b in (8, 6, 4)]
    + [("invert", None), ("voi_fallback", None), ("hist_match", None)]
    + [("gamma", g) for g in (0.5, 0.75, 1.5, 2.0)]
    + [("contrast", c) for c in (0.5, 0.75, 1.25, 1.5)]
    + [("random_intensity", None)]
)


def cached_uint8(dcm: Path, cache_dir: Path) -> np.ndarray:
    key = f"{CACHE_VERSION}:default:{dcm}"
    p = cache_dir / f"{hashlib.sha1(key.encode('utf-8')).hexdigest()}.npy"  # nosec
    return np.load(str(p)) if p.exists() else dicom_to_uint8(dcm)


def voi_fallback_uint8(dcm: Path) -> np.ndarray:
    ds = pydicom.dcmread(str(dcm))
    arr = ds.pixel_array.astype(np.float32)
    try:
        arr = apply_modality_lut(arr, ds).astype(np.float32)
    except Exception:
        pass
    mn, mx = float(arr.min()), float(arr.max())
    arr = np.clip((arr - mn) / (mx - mn + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    return _apply_monochrome1_inversion(arr, ds)


def hist_match(a: np.ndarray, ref_cdf: np.ndarray) -> np.ndarray:
    h = np.bincount(a.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(h) / h.sum()
    lut = np.interp(cdf, ref_cdf, np.arange(256))
    return lut[a].astype(np.uint8)


def degrade(a: np.ndarray, kind: str, level, dcm: Path, ref_cdf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = a.astype(np.float32) / 255.0
    if kind == "none":
        return a
    if kind == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(a, mode="L").save(buf, format="JPEG", quality=int(level))
        return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("L"))
    if kind == "noise":
        x = x + rng.normal(0, level, x.shape).astype(np.float32)
    elif kind == "downscale":
        h, w = a.shape
        small = Image.fromarray(a, mode="L").resize((max(1, w // level), max(1, h // level)), Image.BILINEAR)
        return np.array(small.resize((w, h), Image.BILINEAR))
    elif kind == "crop_bottom":
        return a[: int(round(a.shape[0] * (1 - level / 100)))]
    elif kind == "bit_depth":
        step = 2 ** (8 - level)
        return ((a // step) * step + step // 2).clip(0, 255).astype(np.uint8) if level < 8 else a
    elif kind == "invert":
        return (255 - a).astype(np.uint8)
    elif kind == "voi_fallback":
        return voi_fallback_uint8(dcm)
    elif kind == "hist_match":
        return hist_match(a, ref_cdf)
    elif kind == "gamma":
        x = x ** level
    elif kind == "contrast":
        x = x.mean() + level * (x - x.mean())
    elif kind == "random_intensity":
        x = x ** rng.uniform(0.5, 2.0)
        x = x.mean() + rng.uniform(0.5, 1.5) * (x - x.mean())
    return (np.clip(x, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, encoding="utf-8")))


def bal_acc(p, y):
    pred = p >= 0.5
    return float((pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="adjudicated", choices=("adjudicated", "folder"))
    ap.add_argument("--models", default="M2,M0")
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--anon_root", type=Path, default=Path("/home/miorga/Doctorat/vet_dataset_anon"))
    ap.add_argument("--cache_dir", type=Path, default=SCRIPT_DIR / "cache_dicom_uint8_anon")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "test6_degradations")
    ap.add_argument("--limit", type=int, default=0, help="Images per fold (timing check only).")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.set_num_threads(8)

    models = args.models.split(",")
    run_dirs = {m: args.cv_dir / f"{m}_{args.labels}" for m in models}
    folds = [json.load(open(run_dirs[m] / "folds.json"))["folds"] for m in models]
    assert all(f == folds[0] for f in folds), "folds differ between runs; run them separately"

    all_images = {r["image"]: r for m in models[:1] for f in sorted(glob.glob(str(run_dirs[m] / "fold_*" / "oof_images.csv")))
                  for r in read_csv(Path(f))}
    hists = {}
    for img in all_images:
        hists[img] = np.bincount(cached_uint8(args.anon_root / img, args.cache_dir).ravel(), minlength=256)
    print(f"histograms for {len(hists)} images", flush=True)

    rows = []
    for k in range(len(folds[0])):
        held = read_csv(run_dirs[models[0]] / f"fold_{k}" / "oof_images.csv")
        if args.limit:
            held = held[: args.limit]
        held_imgs = {r["image"] for r in read_csv(run_dirs[models[0]] / f"fold_{k}" / "oof_images.csv")}
        train_h = np.mean([hists[i] / hists[i].sum() for i in hists if i not in held_imgs], axis=0)
        ref_cdf = np.cumsum(train_h)
        nets, tfms, oof = {}, {}, {}
        for m in models:
            net, meta = load_model_from_checkpoint(run_dirs[m] / f"fold_{k}" / "best_model.pt")
            nets[m] = net.eval()
            tfms[m] = make_transforms(int(meta.get("img_size", 224)), augmentation="default", resize_mode="center_crop")[1]
            oof[m] = {r["image"]: float(r["logit_cat"]) - float(r["logit_dog"])
                      for r in read_csv(run_dirs[m] / f"fold_{k}" / "oof_images.csv")}
        rng = np.random.default_rng(args.seed + k)
        for i, r in enumerate(held):
            dcm = args.anon_root / r["image"]
            base = cached_uint8(dcm, args.cache_dir)
            imgs = [Image.fromarray(degrade(base, kind, level, dcm, ref_cdf, rng), mode="L") for kind, level in CONDITIONS]
            for m in models:
                with torch.inference_mode():
                    z = nets[m](torch.stack([tfms[m](im) for im in imgs])).numpy()
                for (kind, level), zi in zip(CONDITIONS, z):
                    rows.append({"model": m, "fold": k, "image": r["image"], "patient": r["patient"], "label": int(r["label"]),
                                 "condition": kind, "level": "" if level is None else level,
                                 "logit": float(zi[1] - zi[0]), "oof_logit": oof[m][r["image"]]})
            if (i + 1) % 20 == 0:
                print(f"fold {k}: {i + 1}/{len(held)} images", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.labels}" + (f"_limit{args.limit}" if args.limit else "")
    with open(args.out_dir / f"test6_image_logits_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    base_check = max(abs(r["logit"] - r["oof_logit"]) for r in rows if r["condition"] == "none")
    summary = {"labels": args.labels, "baseline_max_abs_logit_diff_vs_oof": base_check, "conditions": []}
    lines = [f"# Test 6: degradations ({args.labels} labels, patient level)", "",
             f"Baseline reproduces the out-of-fold logits (max |Δlogit| = {base_check:.2e}).", "",
             "| Model | Condition | Level | Patient acc. | Δ vs none [95% CI] | Patient AUC | Bal. acc. | Patients flipped |",
             "|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(args.seed)
    for m in models:
        per = defaultdict(lambda: defaultdict(list))
        lab = {}
        for r in rows:
            if r["model"] == m:
                per[(r["condition"], r["level"])][r["patient"]].append(1 / (1 + np.exp(-r["logit"])))
                lab[r["patient"]] = r["label"]
        patients = sorted(lab)
        y = np.array([lab[p] for p in patients])
        P = {c: np.array([np.mean(v[p]) for p in patients]) for c, v in per.items()}
        base = P[("none", "")]
        idx = rng.integers(0, len(patients), size=(args.n_boot, len(patients)))
        correct_base = (base >= 0.5) == y
        for kind, level in CONDITIONS:
            c = (kind, "" if level is None else level)
            p = P[c]
            correct = (p >= 0.5) == y
            d = correct.mean() - correct_base.mean()
            boot = correct[idx].mean(1) - correct_base[idx].mean(1)
            ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
            flips = int(((p >= 0.5) != (base >= 0.5)).sum())
            entry = {"model": m, "condition": kind, "level": c[1], "patient_accuracy": float(correct.mean()),
                     "delta_accuracy": float(d), "delta_ci": ci, "patient_auc": auc(p, y),
                     "balanced_accuracy": bal_acc(p, y), "patients_flipped": flips, "n_patients": len(patients)}
            summary["conditions"].append(entry)
            lines.append(f"| {m} | {kind} | {c[1]} | {entry['patient_accuracy']:.3f} | {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                         f"{entry['patient_auc']:.3f} | {entry['balanced_accuracy']:.3f} | {flips} |")
    json.dump(summary, open(args.out_dir / f"test6_summary_{tag}.json", "w"), indent=2)
    (args.out_dir / f"test6_summary_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
