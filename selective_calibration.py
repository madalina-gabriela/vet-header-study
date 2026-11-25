#!/usr/bin/env python3
"""
Tests 4 and 5 (PREREGISTRATION.md): temperature scaling, calibration, and risk–coverage.

Per fold, a temperature is fitted on inner-validation image logits (NLL) and applied to held-out
images; patient probability = mean scaled image probability. Test 5 reports ECE (10 equal-width
bins), Brier and reliability diagrams before/after scaling. Test 4 uses confidence max(p, 1-p) of the
scaled patient probability: risk–coverage curve, AURC, and coverage at 5% target risk with the
threshold chosen on inner-validation patients and applied to the held-out fold.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import beta

SCRIPT_DIR = Path(__file__).resolve().parent
TARGET_RISK = 0.05


def read(path: str, label_map: dict[str, int] | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    z, y, pt = [], [], []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if label_map is not None and r["patient"] not in label_map:
            continue
        z.append(float(r["logit_cat"]) - float(r["logit_dog"]))
        y.append(label_map[r["patient"]] if label_map is not None else int(r["label"]))
        pt.append(r["patient"])
    return np.array(z), np.array(y), pt


def load_label_file(path: Path) -> dict[str, int]:
    return {r["patient"]: int(r["label_v2"]) for r in csv.DictReader(open(path, encoding="utf-8")) if r["label_v2"] != ""}


def patient_probabilities(run_dir: Path, use_temperature: bool = True,
                          label_map: dict[str, int] | None = None) -> tuple[dict[str, float], dict[str, int], list[float]]:
    """Out-of-fold patient P(cat) after per-fold temperature scaling fitted on inner validation."""
    probs, labels, temps = {}, {}, []
    for f in sorted(glob.glob(str(run_dir / "fold_*" / "oof_images.csv"))):
        zv, yv, _ = read(f.replace("oof_images", "inner_val_images"), label_map)
        zh, yh, pth = read(f, label_map)
        t = fit_temperature(zv, yv) if use_temperature else 1.0
        temps.append(t)
        p, y, keys = to_patients(sigmoid(zh / t), yh, pth)
        probs.update(zip(keys, p))
        labels.update(zip(keys, y))
    return probs, labels, temps


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    def nll(log_t):
        p = np.clip(sigmoid(z / np.exp(log_t)), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def to_patients(p: np.ndarray, y: np.ndarray, pt: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    acc, lab = defaultdict(list), {}
    for pi, yi, k in zip(p, y, pt):
        acc[k].append(pi)
        lab[k] = yi
    keys = sorted(acc)
    return np.array([np.mean(acc[k]) for k in keys]), np.array([lab[k] for k in keys]), keys


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(bins) if (idx == b).any()) / len(p))


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[tuple[float, float, int]]:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return [(float(p[idx == b].mean()), float(y[idx == b].mean()), int((idx == b).sum())) for b in range(bins) if (idx == b).any()]


def risk_coverage(conf: np.ndarray, err: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-conf, kind="stable")
    cum_err = np.cumsum(err[order])
    k = np.arange(1, len(err) + 1)
    risk = cum_err / k
    return k / len(err), risk, float(risk.mean())


def threshold_for_risk(conf: np.ndarray, err: np.ndarray, target: float) -> float:
    """Lowest confidence threshold whose accepted set has empirical risk <= target (inf if none)."""
    best = np.inf
    for t in np.unique(conf):
        acc = conf >= t
        if err[acc].mean() <= target:
            best = min(best, t)
    return float(best)


def cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
    return float("nan") if n == 0 else (1.0 if k >= n else float(beta.ppf(1 - alpha, k + 1, n - k)))


def run(run_dir: Path, n_boot: int, seed: int, use_temperature: bool = True,
        label_map: dict[str, int] | None = None) -> dict:
    held_files = sorted(glob.glob(str(run_dir / "fold_*" / "oof_images.csv")))
    P_raw, P_cal, Y, img_raw, img_cal, img_y, accepted, temps, thresholds = [], [], [], [], [], [], [], [], []
    for f in held_files:
        zv, yv, ptv = read(f.replace("oof_images", "inner_val_images"), label_map)
        zh, yh, pth = read(f, label_map)
        t = fit_temperature(zv, yv) if use_temperature else 1.0
        temps.append(t)
        pv, yvp, _ = to_patients(sigmoid(zv / t), yv, ptv)
        conf_v = np.maximum(pv, 1 - pv)
        thr = threshold_for_risk(conf_v, ((pv >= 0.5) != yvp).astype(int), TARGET_RISK)
        thresholds.append(thr)
        pr, yp, _ = to_patients(sigmoid(zh), yh, pth)
        pc, _, _ = to_patients(sigmoid(zh / t), yh, pth)
        P_raw.append(pr); P_cal.append(pc); Y.append(yp)
        accepted.append(np.maximum(pc, 1 - pc) >= thr)
        img_raw.append(sigmoid(zh)); img_cal.append(sigmoid(zh / t)); img_y.append(yh)

    pr, pc, y, acc = map(np.concatenate, (P_raw, P_cal, Y, accepted))
    ir, ic, iy = map(np.concatenate, (img_raw, img_cal, img_y))
    err = ((pc >= 0.5) != y).astype(int)
    conf = np.maximum(pc, 1 - pc)
    cov, risk, aurc = risk_coverage(conf, err)

    rng = np.random.default_rng(seed)
    boot_aurc = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boot_aurc.append(risk_coverage(conf[i], err[i])[2])

    n_acc, e_acc = int(acc.sum()), int(err[acc].sum())
    deferred, e_def = int((~acc).sum()), int(err[~acc].sum())
    upper = cp_upper(e_acc, n_acc)
    return {
        "n_patients": int(len(y)), "temperatures": temps, "thresholds": thresholds,
        "test5": {
            "patient": {"ece_before": ece(pr, y), "ece_after": ece(pc, y),
                        "brier_before": float(np.mean((pr - y) ** 2)), "brier_after": float(np.mean((pc - y) ** 2))},
            "image": {"ece_before": ece(ir, iy), "ece_after": ece(ic, iy),
                      "brier_before": float(np.mean((ir - iy) ** 2)), "brier_after": float(np.mean((ic - iy) ** 2))},
            "reliability_patient_before": reliability(pr, y), "reliability_patient_after": reliability(pc, y),
        },
        "test4": {
            "errors_total": int(err.sum()), "aurc": aurc,
            "aurc_ci": [float(np.percentile(boot_aurc, 2.5)), float(np.percentile(boot_aurc, 97.5))],
            "at_target_risk": {
                "target": TARGET_RISK, "accepted": n_acc, "coverage": n_acc / len(y), "errors_accepted": e_acc,
                "risk_accepted": e_acc / n_acc if n_acc else float("nan"), "cp_upper_one_sided_95": upper,
                "risk_le_target_demonstrated": bool(n_acc and upper <= TARGET_RISK),
                "deferred": deferred, "errors_deferred": e_def,
                "deferred_per_error_caught": deferred / e_def if e_def else float("inf"),
            },
            "curve": {"coverage": cov.tolist(), "risk": risk.tolist()},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "test4_test5")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_temperature", action="store_true", help="Sensitivity analysis: T = 1 in every fold.")
    ap.add_argument("--labels_file", type=Path, default=None,
                    help="Score adjudicated-label runs against this label file (e.g. labels_v2.csv).")
    args = ap.parse_args()
    if args.no_temperature:
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "_no_temperature")
    label_map = load_label_file(args.labels_file) if args.labels_file else None
    if label_map is not None:
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "_" + args.labels_file.stem)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = ("M2_adjudicated", "M0_adjudicated") if label_map else ("M2_adjudicated", "M0_adjudicated", "M2_folder", "M0_folder")
    results = {r: run(args.cv_dir / r, args.n_boot, args.seed, not args.no_temperature, label_map) for r in runs}
    json.dump(results, open(args.out_dir / "test4_test5_results.json", "w"), indent=2)

    lines = ["# Tests 4 and 5 (patient level, out-of-fold)", "",
             "| Run | T per fold | ECE before → after | Brier before → after | AURC [95% CI] | Errors |", "|---|---|---|---|---|---|"]
    for r, v in results.items():
        c, t4 = v["test5"]["patient"], v["test4"]
        lines.append(f"| {r} | {', '.join(f'{t:.2f}' for t in v['temperatures'])} | {c['ece_before']:.3f} → {c['ece_after']:.3f} | "
                     f"{c['brier_before']:.3f} → {c['brier_after']:.3f} | {t4['aurc']:.4f} [{t4['aurc_ci'][0]:.4f}, {t4['aurc_ci'][1]:.4f}] | "
                     f"{t4['errors_total']}/{v['n_patients']} |")
    lines += ["", "Coverage at 5% target risk (threshold chosen on inner validation, applied to held-out fold):", "",
              "| Run | Accepted (coverage) | Errors accepted | One-sided 95% CP upper | Risk ≤ 5% shown | Deferred | Errors among deferred | Deferred per error |",
              "|---|---|---|---|---|---|---|---|"]
    for r, v in results.items():
        a = v["test4"]["at_target_risk"]
        lines.append(f"| {r} | {a['accepted']} ({a['coverage']:.1%}) | {a['errors_accepted']} | {a['cp_upper_one_sided_95']:.3f} | "
                     f"{'yes' if a['risk_le_target_demonstrated'] else 'no'} | {a['deferred']} | {a['errors_deferred']} | {a['deferred_per_error_caught']:.1f} |")
    (args.out_dir / "test4_test5_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for r, ls in (("M2_adjudicated", "-"), ("M0_adjudicated", "--")):
        v = results[r]
        for key, col in (("reliability_patient_before", "tab:gray"), ("reliability_patient_after", "tab:blue")):
            pts = np.array(v["test5"][key])
            axes[0].plot(pts[:, 0], pts[:, 1], ls, marker="o", color=col, label=f"{r.split('_')[0]} {'before' if 'before' in key else 'after'}")
        axes[1].plot(v["test4"]["curve"]["coverage"], v["test4"]["curve"]["risk"], ls, label=r.split("_")[0])
    axes[0].plot([0, 1], [0, 1], ":", color="k")
    axes[0].set(xlabel="Mean predicted P(cat)", ylabel="Observed fraction cats", title="Reliability (patients, adjudicated)")
    axes[1].axhline(TARGET_RISK, color="k", ls=":")
    axes[1].set(xlabel="Coverage", ylabel="Risk (error rate among accepted)", title="Risk–coverage (adjudicated)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_dir / "test4_test5_adjudicated.png", dpi=150)


if __name__ == "__main__":
    main()
