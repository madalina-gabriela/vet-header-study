#!/usr/bin/env python3
"""
Grad-CAM on original images for the occlusion analysis (Amendment 8, item 8).

Twelve animals are drawn with seed 42, one image each. Every image of every animal
misclassified on labels_v3 by the adjudicated M2 or M0 fold model is also mapped.
For each map, the fraction of Grad-CAM activation inside the body mask is recorded
after the same resize and crop as the network input. The map is for the predicted class.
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

from gradcam import GradCAM, get_gradcam_target_layer, load_model_from_checkpoint, overlay_heatmap
from occlusion import body_mask, cached_uint8
from selective_calibration import load_label_file, sigmoid
from transforms_vet import make_transforms

SCRIPT_DIR = Path(__file__).resolve().parent
N_RANDOM = 12
SEED = 42


def animal_table(logits_path: Path, labels: dict[str, int]) -> dict[str, dict[str, float]]:
    probs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with logits_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["condition"] != "none":
                continue
            probs[row["model"]][row["patient"]].append(float(sigmoid(np.float64(row["logit"]))))
    out = {}
    for model, by_animal in probs.items():
        out[model] = {animal: float(np.mean(values)) for animal, values in by_animal.items()}
        if set(out[model]) != set(labels):
            raise SystemExit(f"{model}: animals differ from the label file.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--anon_root", type=Path, default=Path("/home/miorga/Doctorat/vet_dataset_anon"))
    ap.add_argument("--cache_dir", type=Path, default=SCRIPT_DIR / "cache_dicom_uint8_anon")
    ap.add_argument("--logits", type=Path, default=SCRIPT_DIR / "outputs" / "occlusion" / "occlusion_image_logits.csv")
    ap.add_argument("--labels_file", type=Path, default=SCRIPT_DIR / "outputs" / "labels" / "labels_v3.csv")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "occlusion" / "gradcam")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    labels = load_label_file(args.labels_file)
    scores = animal_table(args.logits, labels)
    animals = sorted(labels)
    rng = np.random.default_rng(args.seed)
    chosen_animals = [str(a) for a in rng.choice(animals, size=N_RANDOM, replace=False)]

    images_by_animal: dict[str, list[dict]] = defaultdict(list)
    fold_of_image = {}
    with args.logits.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["model"] != "M2" or row["condition"] != "none":
                continue
            images_by_animal[row["patient"]].append(row)
            fold_of_image[row["image"]] = int(row["fold"])

    selected = []
    for animal in chosen_animals:
        options = sorted(images_by_animal[animal], key=lambda r: r["image"])
        pick = options[int(rng.integers(0, len(options)))]
        selected.append({"group": "random", "animal": animal, "image": pick["image"], "fold": int(pick["fold"])})

    wrong = {model: sorted(a for a in animals if int(scores[model][a] >= 0.5) != labels[a]) for model in ("M2", "M0")}
    for model in ("M2", "M0"):
        for animal in wrong[model]:
            for row in sorted(images_by_animal[animal], key=lambda r: r["image"]):
                selected.append({"group": f"wrong_{model}", "animal": animal, "image": row["image"], "fold": int(row["fold"])})

    # Unique image-model pairs: a random image can also belong to a misclassified animal.
    jobs = []
    seen = set()
    for item in selected:
        for model in ("M2", "M0"):
            if item["group"] == "random" or item["group"] == f"wrong_{model}":
                key = (model, item["image"])
                if key not in seen:
                    seen.add(key)
                    jobs.append({**item, "model": model})

    geo = transforms.Compose([transforms.Resize(int(224 * 1.15)), transforms.CenterCrop((224, 224))])
    eval_tfm = make_transforms(224, augmentation="default", resize_mode="center_crop")[1]
    nets, cams = {}, {}
    for fold in range(5):
        for model in ("M2", "M0"):
            net, meta = load_model_from_checkpoint(args.cv_dir / f"{model}_adjudicated" / f"fold_{fold}" / "best_model.pt")
            net.eval()
            architecture = str(meta.get("architecture", "resnet18"))
            nets[(model, fold)] = net
            cams[(model, fold)] = GradCAM(net, get_gradcam_target_layer(net, architecture))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fraction_rows = []
    for job in jobs:
        image = cached_uint8(args.anon_root / job["image"], args.cache_dir)
        mask, _ = body_mask(image)
        mask_224 = np.asarray(geo(Image.fromarray((mask.astype(np.uint8) * 255), mode="L"))) > 127
        cropped = np.asarray(geo(Image.fromarray(image, mode="L")))
        x = eval_tfm(Image.fromarray(image, mode="L")).unsqueeze(0)
        x.requires_grad_(True)
        net = nets[(job["model"], job["fold"])]
        with torch.no_grad():
            logits = net(x)
        pred = int(torch.argmax(logits, dim=1).item())
        prob_cat = float(torch.softmax(logits, dim=1)[0, 1].item())
        cam = cams[(job["model"], job["fold"])](x, class_index=pred)
        cam_224 = np.asarray(
            Image.fromarray((cam * 255).astype(np.uint8), mode="L").resize((224, 224), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        total = float(cam_224.sum())
        inside = float((cam_224 * mask_224).sum() / total) if total > 1e-8 else float("nan")
        groups = []
        if job["image"] in {item["image"] for item in selected if item["group"] == "random"}:
            groups.append("random")
        for model in ("M2", "M0"):
            if job["model"] == model and job["animal"] in wrong[model]:
                groups.append(f"wrong_{model}")
        overlay = overlay_heatmap(cropped, cam_224)
        code = f"{job['model']}_{Path(job['image']).name}"
        Image.fromarray(overlay).save(args.out_dir / f"{code}.png")
        fraction_rows.append({
            "model": job["model"],
            "groups": ";".join(groups),
            "fold": job["fold"],
            "pred": pred,
            "prob_cat": f"{prob_cat:.6f}",
            "activation_inside_mask": "" if np.isnan(inside) else f"{inside:.6f}",
            "mask_fraction_224": f"{float(mask_224.mean()):.6f}",
        })

    for cam in cams.values():
        cam.close()

    with (args.out_dir / "gradcam_activation.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fraction_rows[0]))
        writer.writeheader()
        writer.writerows(fraction_rows)

    def summarize(group: str, model: str | None = None) -> dict:
        values = []
        for row in fraction_rows:
            if group not in row["groups"].split(";"):
                continue
            if model is not None and row["model"] != model:
                continue
            if row["activation_inside_mask"] == "":
                continue
            values.append(float(row["activation_inside_mask"]))
        arr = np.asarray(values, dtype=float)
        return {
            "n_maps": int(arr.size),
            "mean_activation_inside_mask": float(arr.mean()) if arr.size else None,
            "median_activation_inside_mask": float(np.median(arr)) if arr.size else None,
            "maps_majority_inside": int((arr > 0.5).sum()) if arr.size else 0,
        }

    summary = {
        "seed": args.seed,
        "random_animals": N_RANDOM,
        "wrong_animals": {model: len(wrong[model]) for model in wrong},
        "random": {model: summarize("random", model) for model in ("M2", "M0")},
        "wrong": {model: summarize(f"wrong_{model}", model) for model in ("M2", "M0")},
    }
    (args.out_dir / "gradcam_activation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
