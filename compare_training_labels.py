#!/usr/bin/env python3
"""
Training-label comparison (PREREGISTRATION.md, Amendment 8, item 9).

M0 and M2 trained on folder labels and on adjudicated labels, on the same folds, are both
scored on labels_v3. Animal score is the mean image probability. Intervals use 5000
animal bootstrap resamples, seed 42.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from selective_calibration import load_label_file

SCRIPT_DIR = Path(__file__).resolve().parent
REPS = (0, 1, 2)
CONFIGS = ("M0", "M2")
N_BOOT = 5000
SEED = 42


def animal_scores(path: Path) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            grouped[row["animal_id"]].append(float(row["p_cat"]))
    return {animal: float(np.mean(values)) for animal, values in grouped.items()}


def metrics(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    accuracy = float(((scores >= 0.5) == (y == 1)).mean())
    auc = float(roc_auc_score(y, scores))
    return accuracy, auc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adjudicated_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv_primary")
    ap.add_argument("--folder_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv_primary_folder")
    ap.add_argument("--labels_file", type=Path, default=SCRIPT_DIR / "outputs" / "labels" / "labels_v3.csv")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "training_label_comparison")
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    labels = load_label_file(args.labels_file)
    animals = sorted(labels)
    y = np.array([labels[animal] for animal in animals])
    if len(animals) != 185 or int((y == 0).sum()) != 106 or int((y == 1).sum()) != 79:
        raise SystemExit("labels_v3 scored cohort is not 185 animals, 106 dogs and 79 cats.")

    scores = {}
    for regime, root in (("adjudicated", args.adjudicated_dir), ("folder", args.folder_dir)):
        for config in CONFIGS:
            for rep in REPS:
                path = root / f"rep{rep}" / config / "predictions_images.csv"
                found = animal_scores(path)
                if set(found) != set(animals):
                    raise SystemExit(f"{path}: animals differ from labels_v3.")
                scores[(regime, config, rep)] = np.array([found[animal] for animal in animals])

    rng = np.random.default_rng(args.seed)
    boot_idx = rng.integers(0, len(animals), size=(args.n_boot, len(animals)))

    rows = []
    lines = [
        "# Training-label comparison scored on labels_v3",
        "",
        "Animal score is the mean image probability. Accuracy and AUC are the mean across the three repetitions.",
        "The interval is the 95% animal bootstrap interval of that mean. Difference is folder training minus adjudicated training.",
        "",
        "| Model | Trained on | Accuracy | AUC |",
        "|---|---|---|---|",
    ]
    point = {}
    boot = {}
    for regime in ("adjudicated", "folder"):
        for config in CONFIGS:
            accs = []
            aucs = []
            boot_acc = np.zeros(args.n_boot)
            boot_auc = np.zeros(args.n_boot)
            for rep in REPS:
                acc, auc = metrics(scores[(regime, config, rep)], y)
                accs.append(acc)
                aucs.append(auc)
                for b, idx in enumerate(boot_idx):
                    a, u = metrics(scores[(regime, config, rep)][idx], y[idx])
                    boot_acc[b] += a / len(REPS)
                    boot_auc[b] += u / len(REPS)
            point[(regime, config)] = (float(np.mean(accs)), float(np.mean(aucs)), accs, aucs)
            boot[(regime, config)] = (boot_acc, boot_auc)
            acc_ci = np.percentile(boot_acc, [2.5, 97.5])
            auc_ci = np.percentile(boot_auc, [2.5, 97.5])
            rows.append({
                "model": config,
                "trained_on": regime,
                "accuracy_mean": float(np.mean(accs)),
                "accuracy_ci": [float(acc_ci[0]), float(acc_ci[1])],
                "auc_mean": float(np.mean(aucs)),
                "auc_ci": [float(auc_ci[0]), float(auc_ci[1])],
                "accuracy_by_rep": accs,
                "auc_by_rep": aucs,
            })
            lines.append(
                f"| {config} | {regime} | {np.mean(accs):.3f} [{acc_ci[0]:.3f}, {acc_ci[1]:.3f}] | "
                f"{np.mean(aucs):.3f} [{auc_ci[0]:.3f}, {auc_ci[1]:.3f}] |"
            )

    lines += ["", "| Model | Difference | Accuracy | AUC |", "|---|---|---|---|"]
    contrasts = []
    for config in CONFIGS:
        d_acc = boot[("folder", config)][0] - boot[("adjudicated", config)][0]
        d_auc = boot[("folder", config)][1] - boot[("adjudicated", config)][1]
        acc_ci = np.percentile(d_acc, [2.5, 97.5])
        auc_ci = np.percentile(d_auc, [2.5, 97.5])
        acc_diff = point[("folder", config)][0] - point[("adjudicated", config)][0]
        auc_diff = point[("folder", config)][1] - point[("adjudicated", config)][1]
        contrasts.append({
            "model": config,
            "accuracy_difference": acc_diff,
            "accuracy_ci": [float(acc_ci[0]), float(acc_ci[1])],
            "auc_difference": auc_diff,
            "auc_ci": [float(auc_ci[0]), float(auc_ci[1])],
        })
        lines.append(
            f"| {config} | folder − adjudicated | {acc_diff:+.3f} [{acc_ci[0]:+.3f}, {acc_ci[1]:+.3f}] | "
            f"{auc_diff:+.3f} [{auc_ci[0]:+.3f}, {auc_ci[1]:+.3f}] |"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "labels_file": args.labels_file.name,
        "n_animals": len(animals),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "rows": rows,
        "contrasts": contrasts,
    }
    (args.out_dir / "training_label_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    text = "\n".join(lines) + "\n"
    (args.out_dir / "training_label_comparison.md").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
