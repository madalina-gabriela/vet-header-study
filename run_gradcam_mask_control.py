#!/usr/bin/env python3
"""
Grad-CAM mask control (Amendment 8, item 8).

All 185 animals, one image each, seed 42. For each map, activation density is the
sum of Grad-CAM activation inside a mask divided by that mask's area, after the
same resize and crop as the network. The own-mask density is compared with the
mean density of the same map inside the masks of 20 other animals.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from gradcam import GradCAM, get_gradcam_target_layer, load_model_from_checkpoint
from occlusion import body_mask, cached_uint8
from selective_calibration import load_label_file
from transforms_vet import make_transforms

SCRIPT_DIR = Path(__file__).resolve().parent
SEED = 42
N_OTHER = 20
N_BOOT = 5000


def density(cam: np.ndarray, mask: np.ndarray) -> float:
    area = int(mask.sum())
    if area == 0:
        raise SystemExit("A cropped mask is empty.")
    return float(cam[mask].sum() / area)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--anon_root", type=Path, default=Path("/home/miorga/Doctorat/vet_dataset_anon"))
    ap.add_argument("--cache_dir", type=Path, default=SCRIPT_DIR / "cache_dicom_uint8_anon")
    ap.add_argument("--logits", type=Path, default=SCRIPT_DIR / "outputs" / "occlusion" / "occlusion_image_logits.csv")
    ap.add_argument("--labels_file", type=Path, default=SCRIPT_DIR / "outputs" / "labels" / "labels_v3.csv")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "occlusion" / "gradcam_mask_control")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    labels = load_label_file(args.labels_file)
    animals = sorted(labels)
    if len(animals) != 185:
        raise SystemExit(f"Expected 185 animals, found {len(animals)}.")

    images_by_animal: dict[str, list[str]] = defaultdict(list)
    fold_of = {}
    with args.logits.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["model"] != "M2" or row["condition"] != "none":
                continue
            images_by_animal[row["patient"]].append(row["image"])
            fold_of[row["image"]] = int(row["fold"])
    if set(images_by_animal) != set(animals):
        raise SystemExit("Occlusion logits and labels_v3 animals differ.")

    rng = np.random.default_rng(args.seed)
    chosen = {}
    for animal in animals:
        options = sorted(set(images_by_animal[animal]))
        chosen[animal] = options[int(rng.integers(0, len(options)))]
    others = {}
    for animal in animals:
        pool = [other for other in animals if other != animal]
        others[animal] = [str(x) for x in rng.choice(pool, size=N_OTHER, replace=False)]

    geo = transforms.Compose([transforms.Resize(int(224 * 1.15)), transforms.CenterCrop((224, 224))])
    eval_tfm = make_transforms(224, augmentation="default", resize_mode="center_crop")[1]

    masks = {}
    images = {}
    for i, animal in enumerate(animals, 1):
        image = cached_uint8(args.anon_root / chosen[animal], args.cache_dir)
        mask, _ = body_mask(image)
        images[animal] = image
        masks[animal] = np.asarray(geo(Image.fromarray(mask.astype(np.uint8) * 255, mode="L"))) > 127
        if i % 20 == 0:
            print(f"masks: {i}/{len(animals)}", flush=True)

    nets, cams = {}, {}
    for fold in range(5):
        for model in ("M2", "M0"):
            net, meta = load_model_from_checkpoint(args.cv_dir / f"{model}_adjudicated" / f"fold_{fold}" / "best_model.pt")
            net.eval()
            nets[(model, fold)] = net
            cams[(model, fold)] = GradCAM(net, get_gradcam_target_layer(net, str(meta.get("architecture", "resnet18"))))

    rows = []
    for i, animal in enumerate(animals, 1):
        fold = fold_of[chosen[animal]]
        x = eval_tfm(Image.fromarray(images[animal], mode="L")).unsqueeze(0)
        x.requires_grad_(True)
        for model in ("M2", "M0"):
            net = nets[(model, fold)]
            with torch.no_grad():
                pred = int(torch.argmax(net(x), dim=1).item())
            cam = cams[(model, fold)](x, class_index=pred)
            cam_224 = np.asarray(
                Image.fromarray((cam * 255).astype(np.uint8), mode="L").resize((224, 224), Image.BILINEAR),
                dtype=np.float32,
            ) / 255.0
            own = density(cam_224, masks[animal])
            other_vals = [density(cam_224, masks[other]) for other in others[animal]]
            other = float(np.mean(other_vals))
            rows.append({
                "model": model,
                "animal_index": i,
                "own_density": own,
                "other_density": other,
                "difference": own - other,
            })
        if i % 20 == 0:
            print(f"maps: {i}/{len(animals)}", flush=True)

    for cam in cams.values():
        cam.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "gradcam_mask_control.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["model", "animal_index", "own_density", "other_density", "difference"])
        writer.writeheader()
        writer.writerows(rows)

    boot_rng = np.random.default_rng(args.seed)
    idx = boot_rng.integers(0, len(animals), size=(args.n_boot, len(animals)))
    summary = {"seed": args.seed, "n_animals": len(animals), "n_other_masks": N_OTHER, "n_boot": args.n_boot, "models": {}}
    lines = [
        "# Grad-CAM activation density, own mask versus 20 other masks",
        "",
        "One image per animal, seed 42. Density is activation inside the mask divided by the mask area.",
        "The interval is the 95% animal bootstrap interval of the mean difference.",
        "",
        "| Model | Own density | Other-mask density | Difference [95% CI] |",
        "|---|---|---|---|",
    ]
    for model in ("M2", "M0"):
        own = np.array([r["own_density"] for r in rows if r["model"] == model])
        other = np.array([r["other_density"] for r in rows if r["model"] == model])
        diff = own - other
        boot = np.array([diff[i].mean() for i in idx])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        summary["models"][model] = {
            "own_density_mean": float(own.mean()),
            "other_density_mean": float(other.mean()),
            "difference_mean": float(diff.mean()),
            "difference_ci": [float(lo), float(hi)],
        }
        lines.append(
            f"| {model} | {own.mean():.4f} | {other.mean():.4f} | {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] |"
        )

    text = "\n".join(lines) + "\n"
    (args.out_dir / "gradcam_mask_control.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "gradcam_mask_control.md").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
