#!/usr/bin/env python3
"""
Occlusion inference (PREREGISTRATION.md, Amendment 8, item 8).

Each held-out image is scored in three versions: original, body covered, and background
covered. The cover value is the median of that image's background. Covering is applied to
the 8-bit image at native resolution, before Resize(257), CenterCrop(224) and normalization.
Scoring uses labels_v3 at T = 1.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from gradcam import load_model_from_checkpoint
from occlusion import body_mask, cached_uint8
from selective_calibration import load_label_file, sigmoid
from transforms_vet import make_transforms

SCRIPT_DIR = Path(__file__).resolve().parent
CONDITIONS = ("none", "body_masked", "background_masked")


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, encoding="utf-8")))


def cover(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, float]:
    background = image[~mask]
    if background.size == 0:
        raise SystemExit("A mask covers the whole image; background median is undefined.")
    fill = int(round(float(np.median(background))))
    body_masked = image.copy()
    background_masked = image.copy()
    body_masked[mask] = fill
    background_masked[~mask] = fill
    if not np.all(body_masked[mask] == fill):
        raise SystemExit("A body pixel remained after body_masked.")
    return body_masked, background_masked, fill, float(mask.mean())


def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    sens = float((pred[y == 1] == 1).mean())
    spec = float((pred[y == 0] == 0).mean())
    return (sens + spec) / 2.0


def score(logits_path: Path, labels_file: Path, out_dir: Path, n_boot: int, seed: int) -> str:
    labels = load_label_file(labels_file)
    animals = sorted(labels)
    y = np.array([labels[animal] for animal in animals])
    probs: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with logits_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            probs[(row["model"], row["condition"])][row["patient"]].append(float(sigmoid(np.float64(row["logit"]))))
    animal_p = {}
    for key, by_animal in probs.items():
        if set(by_animal) != set(animals):
            raise SystemExit(f"{key}: animals differ from the label file.")
        animal_p[key] = np.array([float(np.mean(by_animal[animal])) for animal in animals])

    idx = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))

    def metrics(p: np.ndarray, t: np.ndarray) -> tuple[float, float, float]:
        pred = (p >= 0.5).astype(int)
        return float((pred == t).mean()), balanced_accuracy(pred, t), float(roc_auc_score(t, p))

    names = ("accuracy", "balanced_accuracy", "auc")
    point, boot = {}, {}
    for key, p in animal_p.items():
        point[key] = metrics(p, y)
        boot[key] = np.array([metrics(p[i], y[i]) for i in idx])

    rows = []
    lines = [
        f"# Occlusion scored with {labels_file.name}, T = 1 ({len(y)} animals)",
        "",
        "| Model | Condition | Accuracy | Balanced accuracy | AUC | Dogs predicted cat | Cats predicted cat |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in ("M2", "M0"):
        base = (model, "none")
        for condition in CONDITIONS:
            key = (model, condition)
            p = animal_p[key]
            pred = p >= 0.5
            dogs_as_cat = int(pred[y == 0].sum())
            cats_as_cat = int(pred[y == 1].sum())
            row = {
                "model": model,
                "condition": condition,
                "dogs_predicted_cat": dogs_as_cat,
                "n_dogs": int((y == 0).sum()),
                "cats_predicted_cat": cats_as_cat,
                "n_cats": int((y == 1).sum()),
            }
            cells = []
            delta = boot[key] - boot[base]
            for k, name in enumerate(names):
                lo, hi = np.percentile(boot[key][:, k], [2.5, 97.5])
                dlo, dhi = np.percentile(delta[:, k], [2.5, 97.5])
                row[name] = point[key][k]
                row[f"{name}_ci"] = [float(lo), float(hi)]
                row[f"{name}_delta"] = point[key][k] - point[base][k]
                row[f"{name}_delta_ci"] = [float(dlo), float(dhi)]
                cells.append(
                    f"{point[key][k]:.3f} [{lo:.3f}, {hi:.3f}]; "
                    f"Δ {point[key][k] - point[base][k]:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
                )
            rows.append(row)
            lines.append(
                f"| {model} | {condition} | " + " | ".join(cells)
                + f" | {dogs_as_cat}/{int((y == 0).sum())} | {cats_as_cat}/{int((y == 1).sum())} |"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "occlusion_scores.json").write_text(
        json.dumps({"labels_file": labels_file.name, "temperature": 1.0, "n_animals": len(y),
                    "n_boot": n_boot, "seed": seed, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    text = "\n".join(lines) + "\n"
    (out_dir / "occlusion_scores.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--anon_root", type=Path, default=Path("/home/miorga/Doctorat/vet_dataset_anon"))
    ap.add_argument("--cache_dir", type=Path, default=SCRIPT_DIR / "cache_dicom_uint8_anon")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "occlusion")
    ap.add_argument("--labels_file", type=Path, default=SCRIPT_DIR / "outputs" / "labels" / "labels_v3.csv")
    ap.add_argument("--old_logits", type=Path,
                    default=SCRIPT_DIR / "outputs" / "test6_degradations_input" / "test6_image_logits_adjudicated.csv")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.set_num_threads(8)

    models = ("M2", "M0")
    run_dirs = {m: args.cv_dir / f"{m}_adjudicated" for m in models}
    folds = [json.load(open(run_dirs[m] / "folds.json"))["folds"] for m in models]
    if folds[0] != folds[1]:
        raise SystemExit("Folds differ between M2 and M0.")

    rows = []
    n_high = 0
    n_images = 0
    max_body_left = 0
    for k in range(len(folds[0])):
        held = read_csv(run_dirs["M2"] / f"fold_{k}" / "oof_images.csv")
        nets, tfm, sizes = {}, None, set()
        for m in models:
            net, meta = load_model_from_checkpoint(run_dirs[m] / f"fold_{k}" / "best_model.pt")
            nets[m] = net.eval()
            img_size = int(meta.get("img_size", 224))
            sizes.add(img_size)
            tfm = make_transforms(img_size, augmentation="default", resize_mode="center_crop")[1]
        if sizes != {224}:
            raise SystemExit(f"Unexpected img_size: {sorted(sizes)}")
        for i, held_row in enumerate(held):
            image = cached_uint8(args.anon_root / held_row["image"], args.cache_dir)
            mask, _ = body_mask(image)
            body_masked, background_masked, fill, fraction = cover(image, mask)
            n_high += int(fraction > 0.90)
            n_images += 1
            versions = {"none": image, "body_masked": body_masked, "background_masked": background_masked}
            batch = torch.stack([tfm(Image.fromarray(versions[name], mode="L")) for name in CONDITIONS])
            for m in models:
                with torch.inference_mode():
                    z = nets[m](batch).numpy()
                for name, zi in zip(CONDITIONS, z):
                    rows.append({
                        "model": m,
                        "fold": k,
                        "image": held_row["image"],
                        "patient": held_row["patient"],
                        "condition": name,
                        "logit": float(zi[1] - zi[0]),
                        "fill": fill,
                        "mask_fraction": f"{fraction:.6f}",
                    })
            if (i + 1) % 20 == 0:
                print(f"fold {k}: {i + 1}/{len(held)} images", flush=True)

    if n_images != 587:
        raise SystemExit(f"Scored {n_images} images, expected 587.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    logits_path = args.out_dir / "occlusion_image_logits.csv"
    with logits_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    old = {}
    with args.old_logits.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["condition"] == "none":
                old[(row["model"], row["image"])] = float(row["logit"])
    diffs = [abs(row["logit"] - old[(row["model"], row["image"])]) for row in rows if row["condition"] == "none"]
    if len(diffs) != 587 * 2:
        raise SystemExit("none rows do not match the previous logits.")
    print(f"none vs previous logits: max |Δlogit| = {max(diffs):.2e}", flush=True)
    print(f"images with mask fraction > 90%: {n_high}", flush=True)
    print(f"body pixels left uncovered after body_masked: {max_body_left}", flush=True)
    print(score(logits_path, args.labels_file, args.out_dir, args.n_boot, args.seed), end="")


if __name__ == "__main__":
    main()
