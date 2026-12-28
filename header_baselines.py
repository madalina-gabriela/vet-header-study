#!/usr/bin/env python3
"""
Test 3: header-only logistic baselines versus pixels (PREREGISTRATION.md, Test 3 and Amendment 4).

H1 acquisition (kVp, log exposure, ProtocolName), H2 = H1 + weight and sex, H3 = H2 + named breed,
Pixels = the fold's network, Combined = H3 logit + pixel logit stacked on inner validation.
All models are fitted inside the Test 2 folds and scored on held-out patients.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from label_matrix import auc

SCRIPT_DIR = Path(__file__).resolve().parent
CAT_BREEDS = {"British Shorthair"}
NO_BREED = {"", "Mixed / common (no breed specified)"}
C_GRID = [0.001, 0.01, 0.1, 1, 10, 100]


def _float(v) -> float | None:
    try:
        x = float(v)
        return x if x > 0 else None
    except (TypeError, ValueError):
        return None


def read_header(path: Path) -> dict:
    ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    sex = str(getattr(ds, "PatientSex", "")).strip().upper()
    breed = str(getattr(ds, "PatientBirthName", "")).strip()
    return {
        "kvp": _float(getattr(ds, "KVP", None)),
        "exposure": _float(getattr(ds, "ExposureInuAs", None)),
        "protocol": str(getattr(ds, "ProtocolName", "")).strip(),
        "weight": _float(getattr(ds, "PatientWeight", None)),
        "sex": "M" if sex in ("M", "MC") else "F" if sex in ("F", "FS") else "",
        "breed_dog": int(breed not in NO_BREED and breed not in CAT_BREEDS),
        "breed_cat": int(breed in CAT_BREEDS),
    }


class Featurizer:
    """Fitted on inner-training images only."""

    def __init__(self, rows: list[dict], level: str):
        self.level = level
        kvp = np.array([r["kvp"] for r in rows], float)
        exp = np.log([r["exposure"] for r in rows])
        self.kvp_mu, self.kvp_sd = kvp.mean(), kvp.std() or 1.0
        self.exp_mu, self.exp_sd = exp.mean(), exp.std() or 1.0
        self.protocols = sorted({r["protocol"] for r in rows})
        w = np.log([r["weight"] for r in rows if r["weight"]])
        self.w_mu, self.w_sd = w.mean(), w.std() or 1.0

    def __call__(self, rows: list[dict]) -> np.ndarray:
        out = []
        for r in rows:
            f = []
            if self.level != "H1b":
                f += [(r["kvp"] - self.kvp_mu) / self.kvp_sd, (math.log(r["exposure"]) - self.exp_mu) / self.exp_sd]
            if self.level != "H1a":
                f += [float(r["protocol"] == p) for p in self.protocols]
            if self.level in ("H2", "H3"):
                f += [(math.log(r["weight"]) - self.w_mu) / self.w_sd if r["weight"] else 0.0, float(not r["weight"])]
                f += [float(r["sex"] == "M"), float(r["sex"] == "F"), float(r["sex"] == "")]
            if self.level == "H3":
                f += [r["breed_dog"], r["breed_cat"]]
            out.append(f)
        return np.array(out, float)


def fit_header(level: str, tr: list[dict], ytr: np.ndarray, va: list[dict], yva: np.ndarray):
    feat = Featurizer(tr, level)
    xtr, xva = feat(tr), feat(va)
    best = None
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=5000).fit(xtr, ytr)
        loss = log_loss(yva, m.predict_proba(xva)[:, 1], labels=[0, 1])
        if best is None or loss < best[0]:
            best = (loss, c, m)
    return feat, best[2], best[1]


def read_preds(path: str) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        r["label"] = int(r["label"])
        r["pixel_logit"] = float(r["logit_cat"]) - float(r["logit_dog"])
        rows.append(r)
    return rows


def load_label_file(path: Path) -> dict[str, int]:
    """Animal labels from a labels_v2/v3 file. Empty labels are excluded animals."""
    return {
        r["patient"]: int(r["label_v2"])
        for r in csv.DictReader(open(path, encoding="utf-8"))
        if r["label_v2"] != ""
    }


def apply_label_file(rows: list[dict], label_map: dict[str, int]) -> None:
    missing = sorted({r["patient"] for r in rows if r["patient"] not in label_map})
    if missing:
        raise SystemExit(
            "Animals in the predictions are missing from the label file: " + ", ".join(missing)
        )
    for r in rows:
        r["label"] = label_map[r["patient"]]


def patient_scores(rows: list[dict], probs: np.ndarray) -> dict[str, tuple[float, int]]:
    acc = defaultdict(list)
    lab = {}
    for r, p in zip(rows, probs):
        acc[r["patient"]].append(p)
        lab[r["patient"]] = r["label"]
    return {k: (float(np.mean(v)), lab[k]) for k, v in acc.items()}


def bal_acc(p: np.ndarray, y: np.ndarray) -> float:
    pred = p >= 0.5
    return float((pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2)


def run(run_dir: Path, anon_root: Path, n_boot: int, seed: int,
        header_levels: tuple[str, ...] = ("H1", "H2", "H3"),
        labels_file: Path | None = None) -> dict:
    arm_names = list(header_levels) + ["Pixels", "Combined"]
    header_cache: dict[str, dict] = {}

    def hdr(rows):
        for r in rows:
            if r["image"] not in header_cache:
                header_cache[r["image"]] = read_header(anon_root / r["image"])
        return [header_cache[r["image"]] for r in rows]

    all_held = sorted(glob.glob(str(run_dir / "fold_*" / "oof_images.csv")))
    folds = [read_preds(f) for f in all_held]
    inner_val = [read_preds(f.replace("oof_images", "inner_val_images")) for f in all_held]
    # v3 labels replace the adjudicated training and evaluation labels only.
    # Folder runs keep the folder label stored in the prediction files.
    if labels_file is not None and run_dir.name.endswith("_adjudicated"):
        label_map = load_label_file(labels_file)
        for rows in folds + inner_val:
            apply_label_file(rows, label_map)

    scores = {a: {} for a in arm_names}
    chosen_c = defaultdict(list)
    for k, (held, val) in enumerate(zip(folds, inner_val)):
        val_patients = {r["patient"] for r in val}
        held_patients = {r["patient"] for r in held}
        tr = [r for j, f in enumerate(folds) if j != k for r in f if r["patient"] not in val_patients]
        assert not ({r["patient"] for r in tr} & (held_patients | val_patients))
        ytr = np.array([r["label"] for r in tr])
        yva = np.array([r["label"] for r in val])
        h_tr, h_va, h_ho = hdr(tr), hdr(val), hdr(held)

        for level in dict.fromkeys(list(header_levels) + ["H3"]):
            feat, model, c = fit_header(level, h_tr, ytr, h_va, yva)
            chosen_c[level].append(c)
            if level in scores:
                scores[level].update(patient_scores(held, model.predict_proba(feat(h_ho))[:, 1]))
            if level == "H3":
                h3_logit_va = model.decision_function(feat(h_va))
                h3_logit_ho = model.decision_function(feat(h_ho))

        pix_va = np.array([r["pixel_logit"] for r in val])
        pix_ho = np.array([r["pixel_logit"] for r in held])
        scores["Pixels"].update(patient_scores(held, 1 / (1 + np.exp(-pix_ho))))
        stack = LogisticRegression(C=1.0, max_iter=5000).fit(np.c_[h3_logit_va, pix_va], yva)
        scores["Combined"].update(patient_scores(held, stack.predict_proba(np.c_[h3_logit_ho, pix_ho])[:, 1]))

    patients = sorted(scores["Pixels"])
    y = np.array([scores["Pixels"][k][1] for k in patients])
    P = {a: np.array([scores[a][k][0] for k in patients]) for a in arm_names}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(patients), size=(n_boot, len(patients)))
    boot = {a: {"auc": np.array([auc(P[a][i], y[i]) for i in idx]),
                "balanced_accuracy": np.array([bal_acc(P[a][i], y[i]) for i in idx])} for a in arm_names}

    def ci(x):
        return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]

    arms = {a: {"auc": auc(P[a], y), "auc_ci": ci(boot[a]["auc"]),
                "balanced_accuracy": bal_acc(P[a], y), "balanced_accuracy_ci": ci(boot[a]["balanced_accuracy"]),
                "chosen_C": chosen_c.get(a)} for a in arm_names}
    diffs = {}
    for name, a, b in (("Pixels - H3", "Pixels", "H3"), ("Combined - Pixels", "Combined", "Pixels"),
                       ("H3 - H1", "H3", "H1")):
        if a in arms and b in arms:
            diffs[name] = {m: {"difference": arms[a][m] - arms[b][m], "ci": ci(boot[a][m] - boot[b][m])}
                           for m in ("auc", "balanced_accuracy")}
    return {"n_patients": len(patients), "n_cats": int(y.sum()), "arms": arms, "differences": diffs,
            "patients": patients, "labels": y, "patient_probs": P}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--anon_root", type=Path, default=Path("vet_dataset_anon"))
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "test3_header_baselines")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--labels_file", type=Path, default=None,
                    help="Replace labels on _adjudicated runs only. Folder runs are unchanged.")
    args = ap.parse_args()
    if args.labels_file is not None:
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "_" + args.labels_file.stem)

    results = {}
    lines = ["# Test 3: header-only baselines versus pixels (patient level, out-of-fold)", ""]
    for run_name in ("M2_adjudicated", "M0_adjudicated", "M2_folder", "M0_folder"):
        res = run(args.cv_dir / run_name, args.anon_root, args.n_boot, args.seed,
                  labels_file=args.labels_file)
        results[run_name] = {k: v for k, v in res.items() if k not in ("patients", "labels", "patient_probs")}
        lines += [f"## {run_name} ({res['n_patients']} patients, {res['n_cats']} cats)", "",
                  "| Arm | ROC-AUC [95% CI] | Balanced accuracy [95% CI] | C per fold |", "|---|---|---|---|"]
        for a, v in res["arms"].items():
            lines.append(f"| {a} | {v['auc']:.3f} [{v['auc_ci'][0]:.3f}, {v['auc_ci'][1]:.3f}] | "
                         f"{v['balanced_accuracy']:.3f} [{v['balanced_accuracy_ci'][0]:.3f}, {v['balanced_accuracy_ci'][1]:.3f}] | "
                         f"{v['chosen_C'] or ''} |")
        lines += ["", "| Difference | ΔAUC [95% CI] | ΔBalanced accuracy [95% CI] |", "|---|---|---|"]
        for name, d in res["differences"].items():
            lines.append(f"| {name} | {d['auc']['difference']:+.3f} [{d['auc']['ci'][0]:+.3f}, {d['auc']['ci'][1]:+.3f}] | "
                         f"{d['balanced_accuracy']['difference']:+.3f} [{d['balanced_accuracy']['ci'][0]:+.3f}, {d['balanced_accuracy']['ci'][1]:+.3f}] |")
        lines.append("")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out_dir / "test3_results.json", "w"), indent=2)
    (args.out_dir / "test3_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
