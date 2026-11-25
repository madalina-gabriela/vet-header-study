#!/usr/bin/env python3
"""Export Test 6 tables (CSV) and figures (PNG) from the Test 6 and matched-coverage outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
FAMILIES = [("jpeg", "JPEG quality"), ("noise", "Gaussian noise σ"), ("downscale", "Downscale factor"),
            ("crop_bottom", "Bottom rows removed (%)"), ("bit_depth", "Bit depth"), ("gamma", "Gamma"),
            ("contrast", "Contrast factor")]
SINGLE = [("invert", "Inverted"), ("voi_fallback", "VOI fallback"), ("hist_match", "Histogram matched"),
          ("random_intensity", "Random γ + contrast")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="adjudicated", choices=("adjudicated", "folder"))
    ap.add_argument("--test6_dir", type=Path, default=SCRIPT_DIR / "outputs" / "test6_degradations")
    ap.add_argument("--matched", type=Path, default=SCRIPT_DIR / "outputs" / "matched_coverage" / "matched_coverage.json")
    args = ap.parse_args()

    summary = json.load(open(args.test6_dir / f"test6_summary_{args.labels}.json"))
    matched = json.load(open(args.matched)).get(f"test6_{args.labels}", {"rows": []})
    mrows = {(r["model"], r["condition"], str(r["level"])): r for r in matched["rows"]}
    out = args.test6_dir / "export"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for c in summary["conditions"]:
        m = mrows.get((c["model"], c["condition"], str(c["level"])), {})
        rows.append({
            "labels": args.labels, "model": c["model"], "condition": c["condition"], "level": c["level"],
            "n_patients": c["n_patients"], "patient_accuracy": round(c["patient_accuracy"], 4),
            "delta_accuracy": round(c["delta_accuracy"], 4), "delta_ci_low": round(c["delta_ci"][0], 4),
            "delta_ci_high": round(c["delta_ci"][1], 4), "patient_auc": round(c["patient_auc"], 4),
            "balanced_accuracy": round(c["balanced_accuracy"], 4), "patients_flipped": c["patients_flipped"],
            "risk_at_80": round(m["risk@0.80"], 4) if m else "", "delta_risk_at_80": round(m["delta@0.80"], 4) if m else "",
            "delta_risk_at_80_ci_low": round(m["delta_ci@0.80"][0], 4) if m else "",
            "delta_risk_at_80_ci_high": round(m["delta_ci@0.80"][1], 4) if m else "",
            "risk_at_90": round(m["risk@0.90"], 4) if m else "", "delta_risk_at_90": round(m["delta@0.90"], 4) if m else "",
            "delta_risk_at_90_ci_low": round(m["delta_ci@0.90"][0], 4) if m else "",
            "delta_risk_at_90_ci_high": round(m["delta_ci@0.90"][1], 4) if m else "",
        })
    csv_path = out / f"table_test6_{args.labels}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by = {(r["model"], r["condition"], str(r["level"])): r for r in rows}
    base = {m: by[(m, "none", "")] for m in ("M2", "M0")}
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharey=True)
    for ax, (fam, title) in zip(axes.flat, FAMILIES):
        for m, col in (("M2", "tab:blue"), ("M0", "tab:orange")):
            pts = [(float(r["level"]), r["patient_accuracy"], r["delta_ci_low"], r["delta_ci_high"])
                   for r in rows if r["model"] == m and r["condition"] == fam]
            x = [p[0] for p in pts]
            y = [p[1] for p in pts]
            lo = [base[m]["patient_accuracy"] + p[2] for p in pts]
            hi = [base[m]["patient_accuracy"] + p[3] for p in pts]
            ax.plot(x, y, "o-", color=col, label=m)
            ax.fill_between(x, lo, hi, color=col, alpha=0.15)
            ax.axhline(base[m]["patient_accuracy"], color=col, ls=":", lw=1)
        ax.set_title(title, fontsize=10)
        if fam == "jpeg":
            ax.invert_xaxis()
    ax = axes.flat[-1]
    labels = [t for _, t in SINGLE]
    for i, (m, col) in enumerate((("M2", "tab:blue"), ("M0", "tab:orange"))):
        vals = [by[(m, k, "")]["patient_accuracy"] for k, _ in SINGLE]
        ax.bar([j + (i - 0.5) * 0.38 for j in range(len(SINGLE))], vals, width=0.38, color=col, label=m)
        ax.axhline(base[m]["patient_accuracy"], color=col, ls=":", lw=1)
    ax.set_xticks(range(len(SINGLE)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_title("Single conditions", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Patient accuracy")
    axes.flat[0].legend(fontsize=8)
    for ax in axes.flat:
        ax.set_ylim(0.55, 1.0)
    fig.suptitle(f"Test 6: patient accuracy under degradation ({args.labels} labels; band = 95% CI of change; dotted = undegraded)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"fig_test6_accuracy_{args.labels}.png", dpi=150)

    if matched["rows"]:
        conds = [(c["condition"], str(c["level"])) for c in summary["conditions"] if c["model"] == "M2" and c["condition"] != "none"]
        fig, ax = plt.subplots(figsize=(13, 4.5))
        for i, (m, col) in enumerate((("M2", "tab:blue"), ("M0", "tab:orange"))):
            d = [by[(m, c, l)]["delta_risk_at_90"] for c, l in conds]
            lo = [by[(m, c, l)]["delta_risk_at_90"] - by[(m, c, l)]["delta_risk_at_90_ci_low"] for c, l in conds]
            hi = [by[(m, c, l)]["delta_risk_at_90_ci_high"] - by[(m, c, l)]["delta_risk_at_90"] for c, l in conds]
            ax.errorbar([j + (i - 0.5) * 0.3 for j in range(len(conds))], d, yerr=[lo, hi], fmt="o", color=col, label=m, ms=4, capsize=2)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([f"{c} {l}".strip() for c, l in conds], rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("Change in risk at 90% coverage")
        ax.set_title(f"Test 6: change in error rate among the 90% most confident patients ({args.labels} labels)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"fig_test6_risk90_{args.labels}.png", dpi=150)
    print(f"wrote {csv_path} and figures in {out}")


if __name__ == "__main__":
    main()
