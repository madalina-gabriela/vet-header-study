#!/usr/bin/env python3
"""Re-score the Test 6 image logits with a corrected label file, at T = 1 (Amendment 8).

Reads test6_image_logits_adjudicated.csv; no image is read and no network is run.
Reports animal-level accuracy and the risk at 80% and 90% coverage for each condition,
with the change from the undegraded images and 95% animal-level bootstrap intervals.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from matched_coverage import risk_at
from selective_calibration import load_label_file, sigmoid

SCRIPT_DIR = Path(__file__).resolve().parent


def score_logits(logits: Path, labels_file: Path, out_dir: Path, n_boot: int, seed: int) -> str:
    label = load_label_file(labels_file)
    probs: dict = defaultdict(lambda: defaultdict(list))
    order: list = []
    with logits.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = (r["model"], r["condition"], r["level"])
            if key not in probs:
                order.append(key)
            probs[key][r["patient"]].append(float(sigmoid(np.float64(r["logit"]))))
    animals = sorted(label)
    for key in order:
        if set(probs[key]) != set(animals):
            raise SystemExit(f"{key}: animals differ from the label file.")
    y = np.array([label[a] for a in animals])
    idx = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))

    def scores(p: np.ndarray, t: np.ndarray) -> tuple:
        return float(((p >= 0.5) == t).mean()), risk_at(p, t, 0.80), risk_at(p, t, 0.90)

    names = ("accuracy", "risk80", "risk90")
    boot, point = {}, {}
    for key in order:
        p = np.array([np.mean(probs[key][a]) for a in animals])
        point[key] = scores(p, y)
        boot[key] = np.array([scores(p[i], y[i]) for i in idx])

    rows = []
    for key in order:
        base = (key[0], "none", "")
        delta = boot[key] - boot[base]
        row = {"model": key[0], "condition": key[1], "level": key[2]}
        for k, name in enumerate(names):
            lo, hi = np.percentile(delta[:, k], [2.5, 97.5])
            row[name] = point[key][k]
            row[f"{name}_delta"] = point[key][k] - point[base][k]
            row[f"{name}_ci"] = [float(lo), float(hi)]
        rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test6_rescored.json").write_text(
        json.dumps({"labels_file": labels_file.name, "temperature": 1.0, "n_animals": len(y), "rows": rows}, indent=2), encoding="utf-8")
    cell = lambda r, n: f"{r[n]:.3f} | {r[n + '_delta']:+.3f} [{r[n + '_ci'][0]:+.3f}, {r[n + '_ci'][1]:+.3f}]"
    lines = [f"# Test 6 re-scored with {labels_file.name}, T = 1 ({len(y)} animals)", "",
             "| Model | Condition | Level | Accuracy | Change [95% CI] | Risk @80% | Change [95% CI] | Risk @90% | Change [95% CI] |",
             "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['condition']} | {r['level']} | " + " | ".join(cell(r, n) for n in names) + " |" for r in rows]
    text = "\n".join(lines) + "\n"
    (out_dir / "test6_rescored.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logits", type=Path, default=SCRIPT_DIR / "outputs/test6_degradations/test6_image_logits_adjudicated.csv")
    ap.add_argument("--labels_file", type=Path, default=SCRIPT_DIR / "outputs/labels/labels_v3.csv")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs/test6_degradations_labels_v3")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    print(score_logits(args.logits, args.labels_file, args.out_dir, args.n_boot, args.seed), end="")


if __name__ == "__main__":
    main()
