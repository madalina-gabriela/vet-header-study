"""
Training-label x evaluation-label matrix on the adjudicated cohort.

Models trained on folder labels and on adjudicated labels (cv_train.py outputs) are each scored
against both label sets, on the same patients (folder runs restricted to the patients kept in the
adjudicated analysis). Patient-bootstrap resamples are shared by all cells, so differences are paired.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from selective_calibration import load_label_file

SCRIPT_DIR = Path(__file__).resolve().parent


def load_patient_probs(run_dir: Path) -> tuple[dict[str, float], dict[str, int]]:
    probs, labels = defaultdict(list), {}
    for f in sorted(glob.glob(str(run_dir / "fold_*" / "oof_images.csv"))):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            p = 1.0 / (1.0 + np.exp(float(r["logit_dog"]) - float(r["logit_cat"])))
            probs[r["patient"]].append(p)
            labels[r["patient"]] = int(r["label"])
    return {k: float(np.mean(v)) for k, v in probs.items()}, labels


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = (p >= 0.5).astype(int)
    sens = (pred[y == 1] == 1).mean()
    spec = (pred[y == 0] == 0).mean()
    return {
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float((sens + spec) / 2),
        "auc": auc(p, y),
        "errors": int((pred != y).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "label_matrix")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--labels_file", type=Path, default=None)
    args = ap.parse_args()

    runs = {(m, t): load_patient_probs(args.cv_dir / f"{m}_{t}") for m in ("M2", "M0") for t in ("adjudicated", "folder")}
    patients = sorted(runs[("M2", "adjudicated")][0])
    label_sets = {
        "adjudicated": np.array([runs[("M2", "adjudicated")][1][k] for k in patients]),
        "folder": np.array([runs[("M2", "folder")][1][k] for k in patients]),
    }
    if args.labels_file:
        label_map = load_label_file(args.labels_file)
        if set(label_map) != set(patients):
            raise SystemExit("Label file and scored patients differ.")
        label_sets["adjudicated"] = np.array([label_map[k] for k in patients])
    n = len(patients)
    n_changed = int((label_sets["adjudicated"] != label_sets["folder"]).sum())

    rng = np.random.default_rng(args.seed)
    boot_idx = rng.integers(0, n, size=(args.n_boot, n))

    cells, boot = {}, {}
    for (m, t), (probs, _) in runs.items():
        p = np.array([probs[k] for k in patients])
        for e, y in label_sets.items():
            cells[(m, t, e)] = metrics(p, y)
            boot[(m, t, e)] = {
                key: np.array([metrics(p[i], y[i])[key] for i in boot_idx]) for key in ("accuracy", "balanced_accuracy", "auc")
            }

    def ci(a: np.ndarray) -> list[float]:
        return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]

    rows = []
    for (m, t, e), v in cells.items():
        rows.append({"model": m, "trained_on": t, "evaluated_on": e, **v,
                     **{f"{k}_ci": ci(boot[(m, t, e)][k]) for k in boot[(m, t, e)]}})

    contrasts = []
    for m in ("M2", "M0"):
        for name, a, b in (
            ("training effect (scored on adjudicated)", (m, "adjudicated", "adjudicated"), (m, "folder", "adjudicated")),
            ("training effect (scored on folder)", (m, "adjudicated", "folder"), (m, "folder", "folder")),
            ("scoring effect (folder-trained)", (m, "folder", "adjudicated"), (m, "folder", "folder")),
            ("scoring effect (adjudicated-trained)", (m, "adjudicated", "adjudicated"), (m, "adjudicated", "folder")),
        ):
            for k in ("accuracy", "balanced_accuracy", "auc"):
                d = boot[a][k] - boot[b][k]
                contrasts.append({"model": m, "contrast": name, "metric": k,
                                  "difference": cells[a][k] - cells[b][k], "ci": ci(d)})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"n_patients": n, "n_label_changes": n_changed, "n_boot": args.n_boot, "seed": args.seed,
               "cells": rows, "contrasts": contrasts}, open(args.out_dir / "label_matrix.json", "w"), indent=2)

    lines = [f"# Training labels x evaluation labels ({n} patients, {n_changed} with changed label)", "",
             "| Model | Trained on | Scored on | Accuracy | Balanced acc. | AUC | Errors |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda k: f"{r[k]:.3f} [{r[k + '_ci'][0]:.3f}, {r[k + '_ci'][1]:.3f}]"
        lines.append(f"| {r['model']} | {r['trained_on']} | {r['evaluated_on']} | {f('accuracy')} | {f('balanced_accuracy')} | {f('auc')} | {r['errors']} |")
    lines += ["", "| Model | Contrast | Metric | Difference [95% CI] |", "|---|---|---|---|"]
    for c in contrasts:
        lines.append(f"| {c['model']} | {c['contrast']} | {c['metric']} | {c['difference']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] |")
    (args.out_dir / "label_matrix.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
