#!/usr/bin/env python3
"""
Matched-coverage comparisons (PREREGISTRATION.md, Amendment 6).

At coverage c the round(c*n) most confident patients are accepted (confidence max(p, 1-p) of the
temperature-scaled patient probability; ties broken by patient key) and the error rate among them is
reported. All comparisons use the same patients and labels v2, with paired patient-bootstrap intervals.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from selective_calibration import load_label_file, patient_probabilities, sigmoid

SCRIPT_DIR = Path(__file__).resolve().parent
COVERAGES = (0.70, 0.80, 0.90, 0.95, 1.00)


def risk_at(p: np.ndarray, y: np.ndarray, c: float) -> float:
    k = max(1, int(round(c * len(y))))
    order = np.argsort(-np.maximum(p, 1 - p), kind="stable")[:k]
    return float(((p[order] >= 0.5) != y[order]).mean())


def compare(arms: dict[str, np.ndarray], y: np.ndarray, pairs, coverages, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    out = {"risk": {}, "differences": {}}
    boot = {}
    for a, p in arms.items():
        for c in coverages:
            b = np.array([risk_at(p[i], y[i], c) for i in idx])
            boot[(a, c)] = b
            out["risk"][f"{a}@{c:.2f}"] = {"risk": risk_at(p, y, c), "errors": int(round(risk_at(p, y, c) * round(c * len(y)))),
                                          "accepted": int(round(c * len(y))),
                                          "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    for a, b_ in pairs:
        for c in coverages:
            d = boot[(a, c)] - boot[(b_, c)]
            out["differences"][f"{a} - {b_} @{c:.2f}"] = {
                "difference": risk_at(arms[a], y, c) - risk_at(arms[b_], y, c),
                "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def test6_matched(logits_csv: Path, temps: dict[str, list[float]], label_map: dict[str, int] | None,
                  coverages, n_boot: int, seed: int) -> dict:
    acc = defaultdict(lambda: defaultdict(list))
    lab = {}
    for r in csv.DictReader(logits_csv.open(encoding="utf-8")):
        if label_map is not None and r["patient"] not in label_map:
            continue
        t = temps[r["model"]][int(r["fold"])]
        acc[(r["model"], r["condition"], r["level"])][r["patient"]].append(sigmoid(float(r["logit"]) / t))
        lab[r["patient"]] = label_map[r["patient"]] if label_map is not None else int(r["label"])
    patients = sorted(lab)
    y = np.array([lab[p] for p in patients])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    out = []
    for (m, cond, level), per in acc.items():
        p = np.array([np.mean(per[k]) for k in patients])
        base = np.array([np.mean(acc[(m, "none", "")][k]) for k in patients])
        row = {"model": m, "condition": cond, "level": level}
        for c in coverages:
            d = np.array([risk_at(p[i], y[i], c) - risk_at(base[i], y[i], c) for i in idx])
            row[f"risk@{c:.2f}"] = risk_at(p, y, c)
            row[f"delta@{c:.2f}"] = risk_at(p, y, c) - risk_at(base, y, c)
            row[f"delta_ci@{c:.2f}"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        out.append(row)
    return {"n_patients": len(patients), "rows": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--labels_file", type=Path, default=SCRIPT_DIR / "outputs" / "labels" / "labels_v2.csv")
    ap.add_argument("--test6_dir", type=Path, default=SCRIPT_DIR / "outputs" / "test6_degradations")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "matched_coverage")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    label_map = load_label_file(args.labels_file)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results, lines = {}, ["# Matched-coverage comparisons (labels v2, 185 patients)", ""]
    for scaling in ("temperature", "no_temperature"):
        probs = {r: patient_probabilities(args.cv_dir / r, scaling == "temperature", label_map)[0]
                 for r in ("M2_adjudicated", "M0_adjudicated", "M2_folder", "M0_folder")}
        patients = sorted(label_map)
        y = np.array([label_map[k] for k in patients])
        arms = {r: np.array([probs[r][k] for k in patients]) for r in probs}
        pairs = [("M2_adjudicated", "M0_adjudicated"), ("M2_adjudicated", "M2_folder"), ("M0_adjudicated", "M0_folder")]
        res = compare(arms, y, pairs, COVERAGES, args.n_boot, args.seed)
        results[scaling] = res
        lines += [f"## Confidence: {scaling.replace('_', ' ')}", "", "Risk among accepted patients [95% CI]:", "",
                  "| Run | " + " | ".join(f"{c:.0%}" for c in COVERAGES) + " |", "|---|" + "---|" * len(COVERAGES)]
        for a in arms:
            cells = [f"{res['risk'][f'{a}@{c:.2f}']['risk']:.3f} ({res['risk'][f'{a}@{c:.2f}']['errors']}/{res['risk'][f'{a}@{c:.2f}']['accepted']})" for c in COVERAGES]
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines += ["", "Paired differences in risk [95% CI]:", "",
                  "| Comparison | " + " | ".join(f"{c:.0%}" for c in COVERAGES) + " |", "|---|" + "---|" * len(COVERAGES)]
        for a, b in pairs:
            cells = [f"{res['differences'][f'{a} - {b} @{c:.2f}']['difference']:+.3f} [{res['differences'][f'{a} - {b} @{c:.2f}']['ci'][0]:+.3f}, {res['differences'][f'{a} - {b} @{c:.2f}']['ci'][1]:+.3f}]" for c in COVERAGES]
            lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
        lines.append("")

    for labels in ("adjudicated", "folder"):
        f = args.test6_dir / f"test6_image_logits_{labels}.csv"
        if not f.exists():
            lines.append(f"Test 6 ({labels}): not available yet.")
            continue
        temps = {m: patient_probabilities(args.cv_dir / f"{m}_{labels}", True, label_map if labels == "adjudicated" else None)[2]
                 for m in ("M2", "M0")}
        t6 = test6_matched(f, temps, label_map if labels == "adjudicated" else None, (0.80, 0.90), args.n_boot, args.seed)
        results[f"test6_{labels}"] = t6
        lines += [f"## Test 6 at matched coverage ({labels} labels, {t6['n_patients']} patients, temperature-scaled)", "",
                  "| Model | Condition | Level | Risk @80% | Δ vs none @80% [95% CI] | Risk @90% | Δ vs none @90% [95% CI] |",
                  "|---|---|---|---|---|---|---|"]
        for r in t6["rows"]:
            lines.append(f"| {r['model']} | {r['condition']} | {r['level']} | {r['risk@0.80']:.3f} | {r['delta@0.80']:+.3f} "
                         f"[{r['delta_ci@0.80'][0]:+.3f}, {r['delta_ci@0.80'][1]:+.3f}] | {r['risk@0.90']:.3f} | {r['delta@0.90']:+.3f} "
                         f"[{r['delta_ci@0.90'][0]:+.3f}, {r['delta_ci@0.90'][1]:+.3f}] |")
        lines.append("")

    json.dump(results, open(args.out_dir / "matched_coverage.json", "w"), indent=2)
    (args.out_dir / "matched_coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
