#!/usr/bin/env python3
"""
Calibration check for reviewer comments R1.2 and R3.5 (Amendment 8, item 3).

Question: can the unstable temperature (values at the 0.05 search limit) be repaired
if temperature is fitted differently?

Reuses the temperature search, ECE (10 equal-width bins), Brier score, labels_v3
handling, folds and animal aggregation of selective_calibration.py. Compares, for
M2 and M0:

1. T = 1, primary: animal probability = mean of image probabilities.
   T = 1, mean logit: P = sigmoid(mean_logit).
2. Old: T fitted on inner-validation images; animal probability = mean of
   temperature-scaled image probabilities. Verified against
   outputs/test4_test5_labels_v3.
3. Variant (a): T fitted on inner-validation animal mean logits.
4. Variant (b): T of each fold fitted on animal mean logits of the held-out
   predictions of the other four folds.

For (a), (b) and the mean-logit T = 1 row, animal probability is
sigmoid(mean_logit / T). The averaged logit is logit_cat - logit_dog, the same
binary logit used by selective_calibration.read.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from selective_calibration import (
    ece,
    fit_temperature,
    load_label_file,
    read,
    risk_coverage,
    sigmoid,
    threshold_for_risk,
    to_patients,
    TARGET_RISK,
)

SCRIPT_DIR = Path(__file__).resolve().parent
RUNS = ("M2_adjudicated", "M0_adjudicated")
T_LOWER = float(np.exp(-3.0))  # selective_calibration.fit_temperature bounds log T to [-3, 3]
T_AT_LIMIT_ATOL = 1e-6
N_ANIMALS = 185


def fold_files(run_dir: Path) -> list[Path]:
    files = sorted(Path(p) for p in glob.glob(str(run_dir / "fold_*" / "oof_images.csv")))
    if len(files) != 5:
        raise SystemExit(f"{run_dir}: expected 5 oof_images.csv files, found {len(files)}.")
    return files


def inspect_fold_csv(path: Path, expected_fold: int, expected_split: str) -> None:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: empty.")
    folds = {r["fold"] for r in rows}
    splits = {r["split"] for r in rows}
    if folds != {str(expected_fold)}:
        raise SystemExit(f"{path}: fold column {folds} does not match folder fold_{expected_fold}.")
    if splits != {expected_split}:
        raise SystemExit(f"{path}: split {splits} is not {expected_split}.")


def animal_mean_logits(z: np.ndarray, y: np.ndarray, patients: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    acc: dict[str, list[float]] = defaultdict(list)
    lab: dict[str, int] = {}
    for zi, yi, key in zip(z, y, patients):
        acc[key].append(float(zi))
        lab[key] = int(yi)
    keys = sorted(acc)
    return (
        np.array([float(np.mean(acc[k])) for k in keys]),
        np.array([lab[k] for k in keys]),
        keys,
    )


def n_at_limit(temps: list[float]) -> int:
    return int(sum(abs(t - T_LOWER) <= T_AT_LIMIT_ATOL for t in temps))


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    err = ((p >= 0.5) != y).astype(int)
    return {
        "n_animals": int(len(y)),
        "ece": float(ece(p, y)),
        "brier": float(np.mean((p - y) ** 2)),
        "errors": int(err.sum()),
    }


def load_run(run_dir: Path, label_map: dict[str, int]) -> list[dict]:
    folds = []
    oof_animals: set[str] = set()
    for oof_path in fold_files(run_dir):
        fold = int(oof_path.parent.name.split("_")[1])
        inn_path = oof_path.with_name("inner_val_images.csv")
        inspect_fold_csv(oof_path, fold, "held_out")
        inspect_fold_csv(inn_path, fold, "inner_val")
        zv, yv, ptv = read(str(inn_path), label_map)
        zh, yh, pth = read(str(oof_path), label_map)
        inner_set, held_set = set(ptv), set(pth)
        if inner_set & held_set:
            raise SystemExit(f"{run_dir} fold {fold}: inner validation and held-out animals overlap.")
        if oof_animals & held_set:
            raise SystemExit(f"{run_dir} fold {fold}: a held-out animal appears in more than one fold.")
        oof_animals |= held_set
        z_inner, y_inner, keys_inner = animal_mean_logits(zv, yv, ptv)
        z_held, y_held, keys_held = animal_mean_logits(zh, yh, pth)
        folds.append({
            "fold": fold,
            "zv": zv, "yv": yv, "ptv": ptv,
            "zh": zh, "yh": yh, "pth": pth,
            "z_inner": z_inner, "y_inner": y_inner, "keys_inner": keys_inner,
            "z_held": z_held, "y_held": y_held, "keys_held": keys_held,
        })
    if oof_animals != set(label_map):
        missing = sorted(set(label_map) - oof_animals)
        extra = sorted(oof_animals - set(label_map))
        raise SystemExit(f"{run_dir}: held-out animals differ from labels_v3 (missing {missing}, extra {extra}).")
    return folds


def score_old_or_t1(folds: list[dict], use_temperature: bool) -> dict:
    """Existing Test 4/5 scoring: T on inner-validation images; animal P = mean image P."""
    temps, P_raw, P_cal, Y = [], [], [], []
    img_raw, img_cal, img_y = [], [], []
    accepted = []
    thresholds = []
    for fd in folds:
        t = fit_temperature(fd["zv"], fd["yv"]) if use_temperature else 1.0
        temps.append(t)
        pv, yvp, _ = to_patients(sigmoid(fd["zv"] / t), fd["yv"], fd["ptv"])
        thr = threshold_for_risk(np.maximum(pv, 1 - pv), ((pv >= 0.5) != yvp).astype(int), TARGET_RISK)
        thresholds.append(thr)
        pr, yp, _ = to_patients(sigmoid(fd["zh"]), fd["yh"], fd["pth"])
        pc, _, _ = to_patients(sigmoid(fd["zh"] / t), fd["yh"], fd["pth"])
        P_raw.append(pr)
        P_cal.append(pc)
        Y.append(yp)
        accepted.append(np.maximum(pc, 1 - pc) >= thr)
        img_raw.append(sigmoid(fd["zh"]))
        img_cal.append(sigmoid(fd["zh"] / t))
        img_y.append(fd["yh"])
    pr, pc, y = map(np.concatenate, (P_raw, P_cal, Y))
    ir, ic, iy = map(np.concatenate, (img_raw, img_cal, img_y))
    acc = np.concatenate(accepted)
    err = ((pc >= 0.5) != y).astype(int)
    _, _, aurc = risk_coverage(np.maximum(pc, 1 - pc), err)
    n_acc, e_acc = int(acc.sum()), int(err[acc].sum())
    deferred, e_def = int((~acc).sum()), int(err[~acc].sum())
    scored = metrics(pc, y)
    return {
        "temperatures": temps,
        "n_at_0_05_limit": n_at_limit(temps),
        "aggregation": "mean_image_probability",
        "animal_probability": "mean_i sigmoid(z_i / T)",
        "ece": scored["ece"],
        "brier": scored["brier"],
        "errors": scored["errors"],
        "n_animals": scored["n_animals"],
        "ece_before": float(ece(pr, y)),
        "brier_before": float(np.mean((pr - y) ** 2)),
        "image_ece_before": float(ece(ir, iy)),
        "image_ece_after": float(ece(ic, iy)),
        "image_brier_before": float(np.mean((ir - iy) ** 2)),
        "image_brier_after": float(np.mean((ic - iy) ** 2)),
        "thresholds": thresholds,
        "aurc": float(aurc),
        "errors_total": int(err.sum()),
        "at_target_risk": {
            "accepted": n_acc,
            "coverage": n_acc / len(y),
            "errors_accepted": e_acc,
            "deferred": deferred,
            "errors_deferred": e_def,
        },
    }


def score_mean_logit(folds: list[dict], temps: list[float]) -> dict:
    P, Y = [], []
    for fd, t in zip(folds, temps):
        P.append(sigmoid(fd["z_held"] / t))
        Y.append(fd["y_held"])
    p, y = np.concatenate(P), np.concatenate(Y)
    scored = metrics(p, y)
    return {
        "temperatures": temps,
        "n_at_0_05_limit": n_at_limit(temps),
        "aggregation": "mean_logit",
        "animal_probability": "sigmoid(mean_logit / T)",
        **scored,
    }


def variant_a(folds: list[dict]) -> dict:
    temps = [fit_temperature(fd["z_inner"], fd["y_inner"]) for fd in folds]
    return score_mean_logit(folds, temps)


def variant_b(folds: list[dict]) -> dict:
    temps = []
    for i, fd in enumerate(folds):
        z_fit = np.concatenate([folds[j]["z_held"] for j in range(5) if j != i])
        y_fit = np.concatenate([folds[j]["y_held"] for j in range(5) if j != i])
        fit_keys = set()
        for j in range(5):
            if j != i:
                fit_keys.update(folds[j]["keys_held"])
        if fit_keys & set(fd["keys_held"]):
            raise SystemExit(f"variant (b) fold {fd['fold']}: scored animals entered the temperature fit.")
        if len(fit_keys) + len(fd["keys_held"]) != N_ANIMALS:
            raise SystemExit(f"variant (b) fold {fd['fold']}: fit set is not the other four folds.")
        temps.append(fit_temperature(z_fit, y_fit))
    out = score_mean_logit(folds, temps)
    out["n_fit_animals"] = [N_ANIMALS - len(fd["keys_held"]) for fd in folds]
    return out


def almost_equal(a, b, tol: float = 0.0) -> bool:
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(almost_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) <= tol
    return a == b


def verify_against_reference(old: dict, t1: dict, ref: dict, ref_t1: dict) -> dict:
    checks = []

    def add(name: str, got, expected, tol: float = 0.0) -> None:
        ok = almost_equal(got, expected, tol)
        checks.append({"name": name, "got": got, "expected": expected, "match": ok})

    add("n_patients", old["n_animals"], ref["n_patients"])
    add("temperatures", old["temperatures"], ref["temperatures"])
    add("ece_before", old["ece_before"], ref["test5"]["patient"]["ece_before"])
    add("ece_after", old["ece"], ref["test5"]["patient"]["ece_after"])
    add("brier_before", old["brier_before"], ref["test5"]["patient"]["brier_before"])
    add("brier_after", old["brier"], ref["test5"]["patient"]["brier_after"])
    add("image_ece_before", old["image_ece_before"], ref["test5"]["image"]["ece_before"])
    add("image_ece_after", old["image_ece_after"], ref["test5"]["image"]["ece_after"])
    add("image_brier_before", old["image_brier_before"], ref["test5"]["image"]["brier_before"])
    add("image_brier_after", old["image_brier_after"], ref["test5"]["image"]["brier_after"])
    add("errors_total", old["errors_total"], ref["test4"]["errors_total"])
    add("thresholds", old["thresholds"], ref["thresholds"])
    add("aurc", old["aurc"], ref["test4"]["aurc"])
    add("accepted", old["at_target_risk"]["accepted"], ref["test4"]["at_target_risk"]["accepted"])
    add("coverage", old["at_target_risk"]["coverage"], ref["test4"]["at_target_risk"]["coverage"])
    add("errors_accepted", old["at_target_risk"]["errors_accepted"], ref["test4"]["at_target_risk"]["errors_accepted"])
    add("deferred", old["at_target_risk"]["deferred"], ref["test4"]["at_target_risk"]["deferred"])
    add("errors_deferred", old["at_target_risk"]["errors_deferred"], ref["test4"]["at_target_risk"]["errors_deferred"])
    add("t1_n_patients", t1["n_animals"], ref_t1["n_patients"])
    add("t1_temperatures", t1["temperatures"], ref_t1["temperatures"])
    add("t1_ece", t1["ece"], ref_t1["test5"]["patient"]["ece_before"])
    add("t1_brier", t1["brier"], ref_t1["test5"]["patient"]["brier_before"])
    add("t1_errors", t1["errors_total"], ref_t1["test4"]["errors_total"])
    add("t1_image_ece", t1["image_ece_before"], ref_t1["test5"]["image"]["ece_before"])
    add("t1_image_brier", t1["image_brier_before"], ref_t1["test5"]["image"]["brier_before"])
    failed = [c["name"] for c in checks if not c["match"]]
    md_temps_got = [f"{t:.2f}" for t in old["temperatures"]]
    md_temps_ref = [f"{t:.2f}" for t in ref["temperatures"]]
    return {
        "all_matched": not failed,
        "failed": failed,
        "n_checks": len(checks),
        "markdown_temperatures_got": md_temps_got,
        "markdown_temperatures_reference": md_temps_ref,
        "checks": checks,
    }


def fmt_temps(temps: list[float]) -> str:
    return "; ".join(f"{t:.2f}" for t in temps)


def variant_row(network: str, name: str, block: dict) -> dict:
    return {
        "network": network,
        "variant": name,
        "temperatures": block["temperatures"],
        "n_at_0_05_limit": block["n_at_0_05_limit"],
        "ece": block["ece"],
        "brier": block["brier"],
        "errors": block["errors"],
        "n_animals": block["n_animals"],
        "aggregation": block["aggregation"],
        "animal_probability": block["animal_probability"],
    }


def write_report(path: Path, payload: dict) -> None:
    lines = [
        "# Calibration check (labels_v3): temperature fitting variants",
        "",
        "Reviewer comments R1.2 and R3.5; Amendment 8, item 3.",
        "Question: can the unstable temperature (values at the 0.05 search limit) be repaired if temperature is fitted differently?",
        "",
        "Scoring uses labels_v3 (185 animals). The binary image logit is `logit_cat - logit_dog`,",
        "the same contrast as `selective_calibration.read`. Temperature is the NLL fit of",
        "`selective_calibration.fit_temperature` (bounded search on log T in [-3, 3], so the",
        f"lower limit is exp(-3) = {T_LOWER:.6f}, reported as 0.05). ECE uses 10 equal-width bins.",
        "Brier score is the mean squared error of P(cat). Errors are animal-level misclassifications",
        "at threshold 0.5.",
        "",
        "Primary T = 1 keeps the study rule: animal probability is the mean of image probabilities.",
        "The mean-logit T = 1 row uses P = sigmoid(mean logit) so that T = 1 can be compared with",
        "variants (a) and (b), whose animal probability is sigmoid(mean logit / T).",
        "",
        "## Verification against test4_test5_labels_v3",
        "",
    ]
    for run, ver in payload["verification"].items():
        status = "matched" if ver["all_matched"] else "DID NOT MATCH"
        lines.append(
            f"- {run}: {status} ({ver['n_checks']} checks). "
            f"Temperatures {', '.join(ver['markdown_temperatures_got'])}."
        )
        if ver["failed"]:
            lines.append(f"  Failed: {', '.join(ver['failed'])}.")
    lines += [
        "",
        "The old variant reproduced temperatures, patient and image ECE and Brier, error counts,",
        "risk-coverage thresholds, AURC point values, and coverage at 5% target risk.",
        "T = 1 mean-probability ECE, Brier and errors also matched `test4_test5_no_temperature_labels_v3`.",
        "Bootstrap intervals were not recomputed.",
        "",
    ]
    for network, block in payload["networks"].items():
        lines += [
            f"## {network}",
            "",
            "| Variant | T per fold | n at 0.05 | ECE | Brier | Errors |",
            "|---|---|---|---|---|---|",
        ]
        for row in block["rows"]:
            lines.append(
                f"| {row['variant']} | {fmt_temps(row['temperatures'])} | {row['n_at_0_05_limit']} | "
                f"{row['ece']:.3f} | {row['brier']:.3f} | {row['errors']}/{row['n_animals']} |"
            )
        differ = block["t1_mean_probability_vs_mean_logit"]
        lines += [
            "",
            f"Mean-probability T = 1 and mean-logit T = 1 differ: "
            f"{'yes' if differ['differ'] else 'no'}. "
            f"Maximum absolute probability difference {differ['max_abs_p_diff']:.3f}; "
            f"{differ['n_animals_p_differ']} animals have different probabilities; "
            f"{differ['n_animals_class_differ']} "
            f"{'animal has' if differ['n_animals_class_differ'] == 1 else 'animals have'} "
            f"different threshold-0.5 decisions.",
            "",
        ]
    still = payload["limit_still_occurs"]
    lines += [
        "## Does 0.05 still occur?",
        "",
        f"- Variant (a): M2 {still['M2_adjudicated']['a']} of 5 temperatures at the limit; "
        f"M0 {still['M0_adjudicated']['a']} of 5.",
        f"- Variant (b): M2 {still['M2_adjudicated']['b']} of 5 temperatures at the limit; "
        f"M0 {still['M0_adjudicated']['b']} of 5.",
        "",
        "Fitting T on animal mean logits of inner validation does not remove the 0.05 limit.",
        "Fitting each fold's T on the held-out animal mean logits of the other four folds does not hit that limit.",
        "",
        "## Definitions chosen",
        "",
        "- Averaged logit: `logit_cat - logit_dog` on each image, then the arithmetic mean of those image logits.",
        "- labels_v3 replaces the `label` column stored in the image CSVs (one animal differs).",
        "- Variant (b) uses the existing held-out predictions: each of the other four folds contributes",
        "  the out-of-fold animal mean logits of that fold's model. The scored fold is excluded from the fit.",
        "- A temperature is counted at the 0.05 limit when it equals exp(-3) within 1e-6.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "network", "variant", "t_fold0", "t_fold1", "t_fold2", "t_fold3", "t_fold4",
        "n_at_0_05_limit", "ece", "brier", "errors", "n_animals", "aggregation", "animal_probability",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "network": row["network"],
                "variant": row["variant"],
                "t_fold0": row["temperatures"][0],
                "t_fold1": row["temperatures"][1],
                "t_fold2": row["temperatures"][2],
                "t_fold3": row["temperatures"][3],
                "t_fold4": row["temperatures"][4],
                "n_at_0_05_limit": row["n_at_0_05_limit"],
                "ece": row["ece"],
                "brier": row["brier"],
                "errors": row["errors"],
                "n_animals": row["n_animals"],
                "aggregation": row["aggregation"],
                "animal_probability": row["animal_probability"],
            })


def t1_difference(folds: list[dict]) -> dict:
    p_mean, p_logit = [], []
    for fd in folds:
        pr, _, keys_p = to_patients(sigmoid(fd["zh"]), fd["yh"], fd["pth"])
        if keys_p != fd["keys_held"]:
            raise SystemExit("mean-probability and mean-logit animal keys differ.")
        p_mean.append(pr)
        p_logit.append(sigmoid(fd["z_held"]))
    pm, pl = np.concatenate(p_mean), np.concatenate(p_logit)
    return {
        "differ": bool(np.max(np.abs(pm - pl)) > 1e-12),
        "max_abs_p_diff": float(np.max(np.abs(pm - pl))),
        "n_animals_p_differ": int(np.sum(np.abs(pm - pl) > 1e-12)),
        "n_animals_class_differ": int(np.sum((pm >= 0.5) != (pl >= 0.5))),
        "mean_probability": metrics(pm, np.concatenate([fd["y_held"] for fd in folds])),
        "mean_logit": metrics(pl, np.concatenate([fd["y_held"] for fd in folds])),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--labels_file", type=Path, default=SCRIPT_DIR / "outputs" / "labels" / "labels_v3.csv")
    ap.add_argument("--ref_calibrated", type=Path,
                    default=SCRIPT_DIR / "outputs" / "test4_test5_labels_v3" / "test4_test5_results.json")
    ap.add_argument("--ref_t1", type=Path,
                    default=SCRIPT_DIR / "outputs" / "test4_test5_no_temperature_labels_v3" / "test4_test5_results.json")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "calibration_labels_v3")
    args = ap.parse_args()

    label_map = load_label_file(args.labels_file)
    if len(label_map) != N_ANIMALS:
        raise SystemExit(f"labels_v3 scored cohort is not {N_ANIMALS} animals.")
    ref = json.loads(args.ref_calibrated.read_text(encoding="utf-8"))
    ref_t1 = json.loads(args.ref_t1.read_text(encoding="utf-8"))

    payload = {
        "labels_file": args.labels_file.name,
        "n_animals": N_ANIMALS,
        "logit": "logit_cat - logit_dog",
        "temperature_fit": "selective_calibration.fit_temperature, NLL, bounds log T in [-3, 3]",
        "t_lower_limit": T_LOWER,
        "ece_bins": 10,
        "threshold": 0.5,
        "verification": {},
        "networks": {},
        "limit_still_occurs": {},
        "rows": [],
    }

    for run in RUNS:
        folds = load_run(args.cv_dir / run, label_map)
        t1 = score_old_or_t1(folds, use_temperature=False)
        old = score_old_or_t1(folds, use_temperature=True)
        t1_logit = score_mean_logit(folds, [1.0] * 5)
        a = variant_a(folds)
        b = variant_b(folds)
        ver = verify_against_reference(old, t1, ref[run], ref_t1[run])
        if not ver["all_matched"]:
            raise SystemExit(f"{run}: old variant did not reproduce the reference ({ver['failed']}).")
        differ = t1_difference(folds)
        rows = [
            variant_row(run, "T=1 mean probability (primary)", t1),
            variant_row(run, "T=1 mean logit", t1_logit),
            variant_row(run, "Old: T on inner-validation images", old),
            variant_row(run, "(a) T on inner-validation animal mean logits", a),
            variant_row(run, "(b) crossed T on other folds' held-out animal mean logits", b),
        ]
        payload["verification"][run] = ver
        payload["networks"][run] = {
            "t1_mean_probability": t1,
            "t1_mean_logit": t1_logit,
            "old": old,
            "a": a,
            "b": b,
            "t1_mean_probability_vs_mean_logit": differ,
            "rows": rows,
        }
        payload["limit_still_occurs"][run] = {"a": a["n_at_0_05_limit"], "b": b["n_at_0_05_limit"]}
        payload["rows"].extend(rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "calibration_check.json"
    md_path = args.out_dir / "calibration_check.md"
    csv_path = args.out_dir / "calibration_check.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csv(csv_path, payload["rows"])
    write_report(md_path, payload)
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
