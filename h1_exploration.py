#!/usr/bin/env python3
"""
Exploratory follow-up to Test 3 (PREREGISTRATION.md, Amendment 5).

1. Pixel AUC within quartile strata of the out-of-fold H1 patient score.
2. H1 split into H1a (kVp, log exposure) and H1b (ProtocolName), plus ProtocolName codes by species.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from header_baselines import SCRIPT_DIR, read_header, run
from label_matrix import auc

MIN_PER_CLASS = 5


def stratified_auc(h1: np.ndarray, pix: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> list[dict]:
    edges = np.quantile(h1, [0.25, 0.5, 0.75])
    stratum = np.searchsorted(edges, h1, side="right")
    rng = np.random.default_rng(seed)
    out = []
    for s in range(4):
        m = stratum == s
        ys, hs, ps = y[m], h1[m], pix[m]
        row = {"stratum": s + 1, "h1_range": [float(hs.min()), float(hs.max())], "n": int(m.sum()),
               "cats": int(ys.sum()), "pixel_errors": int(((ps >= 0.5) != ys).sum())}
        if min(ys.sum(), len(ys) - ys.sum()) >= MIN_PER_CLASS:
            idx = rng.integers(0, len(ys), size=(n_boot, len(ys)))
            for name, sc in (("h1_auc", hs), ("pixel_auc", ps)):
                b = np.array([auc(sc[i], ys[i]) for i in idx])
                row[name] = auc(sc, ys)
                row[name + "_ci"] = [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
        out.append(row)
    return out


def protocol_table(anon_root: Path) -> list[dict]:
    counts = defaultdict(Counter)
    for f in sorted(anon_root.glob("*/*/*")):
        counts[read_header(f)["protocol"]][f.parts[-3]] += 1
    rows = []
    for code, c in sorted(counts.items(), key=lambda kv: (len(kv[0]), kv[0])):
        dog, cat = c.get("Catei", 0), c.get("Pisici", 0)
        rows.append({"protocol": code, "dog_images": dog, "cat_images": cat,
                     "single_species": dog == 0 or cat == 0})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--anon_root", type=Path, default=Path("vet_dataset_anon"))
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "h1_exploration")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--labels_file", type=Path, default=None,
                    help="Passed to header_baselines.run. Applied to _adjudicated runs only.")
    args = ap.parse_args()
    if args.labels_file is not None:
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "_" + args.labels_file.stem)

    fmt = lambda v, ci: f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    results = {}
    lines = ["# Exploratory: what H1 carries, and pixel AUC conditional on H1", "",
             "Protocol table uses archive folders (images), not adjudicated labels.", ""]
    for run_name in ("M2_adjudicated", "M0_adjudicated", "M2_folder", "M0_folder"):
        res = run(args.cv_dir / run_name, args.anon_root, args.n_boot, args.seed,
                  header_levels=("H1", "H1a", "H1b"), labels_file=args.labels_file)
        y, P = res["labels"], res["patient_probs"]
        strata = stratified_auc(P["H1"], P["Pixels"], y, args.n_boot, args.seed)
        results[run_name] = {"arms": {a: res["arms"][a] for a in ("H1", "H1a", "H1b", "Pixels")}, "h1_strata": strata}
        lines += [f"## {run_name} ({res['n_patients']} patients, {res['n_cats']} cats)", "",
                  "| Arm | ROC-AUC [95% CI] | Balanced accuracy [95% CI] |", "|---|---|---|"]
        for a in ("H1", "H1a", "H1b", "Pixels"):
            v = res["arms"][a]
            lines.append(f"| {a} | {fmt(v['auc'], v['auc_ci'])} | {fmt(v['balanced_accuracy'], v['balanced_accuracy_ci'])} |")
        lines += ["", "| H1 quartile | H1 score range | n | Cats | H1 AUC | Pixel AUC | Pixel errors |", "|---|---|---|---|---|---|---|"]
        for s in strata:
            h = fmt(s["h1_auc"], s["h1_auc_ci"]) if "h1_auc" in s else "n/a"
            p = fmt(s["pixel_auc"], s["pixel_auc_ci"]) if "pixel_auc" in s else "n/a"
            lines.append(f"| Q{s['stratum']} | {s['h1_range'][0]:.2f}–{s['h1_range'][1]:.2f} | {s['n']} | {s['cats']} | {h} | {p} | {s['pixel_errors']} |")
        lines.append("")

    proto = protocol_table(args.anon_root)
    results["protocol_by_folder"] = proto
    lines += ["## ProtocolName codes by archive folder (images)", "", "| Code | Dog | Cat | Single species |", "|---|---|---|---|"]
    lines += [f"| {r['protocol']} | {r['dog_images']} | {r['cat_images']} | {'yes' if r['single_species'] else ''} |" for r in proto]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out_dir / "h1_exploration.json", "w"), indent=2)
    (args.out_dir / "h1_exploration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
