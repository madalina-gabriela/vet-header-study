#!/usr/bin/env python3
"""Agreement of adjudicated M0 and M2, and images-per-animal groups (labels_v3).

Network agreement is Amendment 8, item 6. Groups are Amendment 8, item 5:
accuracy by number of images (1, 2-3, 4 or more). Animal-weighted training is
indicated only if accuracy differs between those groups by more than 5
percentage points with both networks.

Scoring uses labels_v3, T = 1, animal mean probability, threshold 0.5.
Predictions are the adjudicated M0 and M2 out-of-fold files under outputs/cv.
This script does not train.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from header_baselines import load_label_file
from selective_calibration import sigmoid

SCRIPT_DIR = Path(__file__).resolve().parent
N_BOOT = 5000
SEED = 42
N_ANIMALS = 185
GROUPS = ("1", "2-3", "4 or more")
STATED = {
    "n_same_prediction": 169,
    "n_animals": 185,
    "percent_same_rounded": 91.4,
    "kappa_rounded": 0.82,
    "n_misclassified_by_both": 1,
}


def load_oof(run_dir: Path, labels: dict[str, int]) -> tuple[dict[str, float], dict[str, int]]:
    """Mean image P(cat) at T = 1, and image count, from held-out oof_images.csv."""
    image_probs: dict[str, list[float]] = defaultdict(list)
    n_images: dict[str, int] = defaultdict(int)
    paths = sorted(glob.glob(str(run_dir / "fold_*" / "oof_images.csv")))
    if len(paths) != 5:
        raise SystemExit(f"{run_dir}: expected 5 oof_images.csv files, found {len(paths)}.")
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                patient = row["patient"]
                if patient not in labels:
                    continue
                logit = float(row["logit_cat"]) - float(row["logit_dog"])
                image_probs[patient].append(float(sigmoid(np.asarray(logit))))
                n_images[patient] += 1
    missing = sorted(set(labels) - set(image_probs))
    extra = sorted(set(image_probs) - set(labels))
    if missing or extra:
        raise SystemExit(f"{run_dir}: animals differ from labels_v3 (missing {missing}, extra {extra}).")
    probs = {patient: float(np.mean(values)) for patient, values in image_probs.items()}
    return probs, dict(n_images)


def image_group(n_images: int) -> str:
    if n_images == 1:
        return "1"
    if n_images <= 3:
        return "2-3"
    return "4 or more"


def call_cat(prob: float) -> int:
    return int(prob >= 0.5)


def bootstrap_group_accuracy(
    animals: list[str],
    y: np.ndarray,
    pred: np.ndarray,
    group_of: np.ndarray,
    group: str,
    draws: np.ndarray,
) -> tuple[float, float, float, int]:
    mask = group_of == group
    point = float(np.mean(pred[mask] == y[mask]))
    reps: list[float] = []
    dropped = 0
    for draw in draws:
        drawn_mask = group_of[draw] == group
        if not np.any(drawn_mask):
            dropped += 1
            continue
        reps.append(float(np.mean(pred[draw][drawn_mask] == y[draw][drawn_mask])))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return point, float(lo), float(hi), dropped


def fmt_pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--labels_file", type=Path, default=SCRIPT_DIR / "outputs" / "labels" / "labels_v3.csv")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "agreement_groups_labels_v3")
    args = ap.parse_args()

    labels = load_label_file(args.labels_file)
    if len(labels) != N_ANIMALS or sum(v == 0 for v in labels.values()) != 106 or sum(v == 1 for v in labels.values()) != 79:
        raise SystemExit("labels_v3 scored cohort is not 185 animals, 106 dogs and 79 cats.")
    animals = sorted(labels)
    m0_prob, n_m0 = load_oof(args.cv_dir / "M0_adjudicated", labels)
    m2_prob, n_m2 = load_oof(args.cv_dir / "M2_adjudicated", labels)
    if n_m0 != n_m2:
        raise SystemExit("M0 and M2 image counts per animal differ.")
    if sum(n_m0.values()) != 587:
        raise SystemExit(f"Image count is {sum(n_m0.values())}, not 587.")

    y = np.asarray([labels[a] for a in animals], dtype=int)
    pred0 = np.asarray([call_cat(m0_prob[a]) for a in animals], dtype=int)
    pred2 = np.asarray([call_cat(m2_prob[a]) for a in animals], dtype=int)
    n_images = np.asarray([n_m0[a] for a in animals], dtype=int)
    group_of = np.asarray([image_group(int(n)) for n in n_images])

    n_same = int(np.sum(pred0 == pred2))
    n_diff = int(np.sum(pred0 != pred2))
    percent_same = 100.0 * n_same / N_ANIMALS
    kappa = float(cohen_kappa_score(pred0, pred2))
    both_wrong = [animals[i] for i in range(N_ANIMALS) if pred0[i] != y[i] and pred2[i] != y[i]]
    m0_wrong = [animals[i] for i in range(N_ANIMALS) if pred0[i] != y[i]]
    m2_wrong = [animals[i] for i in range(N_ANIMALS) if pred2[i] != y[i]]

    match_same = n_same == STATED["n_same_prediction"]
    match_pct = round(percent_same, 1) == STATED["percent_same_rounded"]
    match_kappa = round(kappa, 2) == STATED["kappa_rounded"]
    match_both = len(both_wrong) == STATED["n_misclassified_by_both"]
    figures_match = match_same and match_pct and match_kappa and match_both

    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, N_ANIMALS, size=(N_BOOT, N_ANIMALS))

    group_rows = []
    acc = {"M0": {}, "M2": {}}
    for model, pred in (("M0", pred0), ("M2", pred2)):
        for group in GROUPS:
            point, lo, hi, dropped = bootstrap_group_accuracy(animals, y, pred, group_of, group, draws)
            mask = group_of == group
            n = int(np.sum(mask))
            n_err = int(np.sum(pred[mask] != y[mask]))
            acc[model][group] = point
            group_rows.append(
                {
                    "model": model,
                    "images_per_animal": group,
                    "n_animals": n,
                    "n_dogs": int(np.sum((y == 0) & mask)),
                    "n_cats": int(np.sum((y == 1) & mask)),
                    "n_errors": n_err,
                    "animal_accuracy": point,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_boot": N_BOOT,
                    "n_dropped_empty": dropped,
                    "seed": SEED,
                }
            )

    range_pp = {
        model: 100.0 * (max(acc[model].values()) - min(acc[model].values()))
        for model in ("M0", "M2")
    }
    exceeds_5pp = {model: range_pp[model] > 5.0 for model in ("M0", "M2")}
    weighted_training_indicated = bool(exceeds_5pp["M0"] and exceeds_5pp["M2"])

    region_ci_path = SCRIPT_DIR / "outputs" / "cv_primary" / "analysis" / "region_accuracy_ci.csv"
    region_rows = list(csv.DictReader(region_ci_path.open(encoding="utf-8"))) if region_ci_path.is_file() else []

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "labels_file": str(args.labels_file.relative_to(SCRIPT_DIR)),
        "predictions": {
            "M0": "outputs/cv/M0_adjudicated/fold_*/oof_images.csv",
            "M2": "outputs/cv/M2_adjudicated/fold_*/oof_images.csv",
        },
        "scoring": {
            "temperature": 1,
            "animal_probability": "mean image probability",
            "threshold": 0.5,
            "n_animals": N_ANIMALS,
            "n_images": 587,
        },
        "stated_by_user": STATED,
        "recomputed_agreement": {
            "n_same_prediction": n_same,
            "n_different_prediction": n_diff,
            "percent_same": percent_same,
            "percent_same_rounded_1_decimal": round(percent_same, 1),
            "cohen_kappa": kappa,
            "cohen_kappa_rounded_2_decimals": round(kappa, 2),
            "n_misclassified_by_both": len(both_wrong),
            "animals_misclassified_by_both": both_wrong,
            "n_errors_M0": len(m0_wrong),
            "n_errors_M2": len(m2_wrong),
            "animals_wrong_M0": m0_wrong,
            "animals_wrong_M2": m2_wrong,
        },
        "stated_figures_match_recomputed": figures_match,
        "groups_definition": (
            "PREREGISTRATION.md Amendment 8, item 5: accuracy by number of images "
            "(1, 2-3, 4 or more). Animal-weighted training is indicated only if "
            "accuracy differs between groups by more than 5 percentage points with both networks."
        ),
        "images_per_animal_counts": {group: int(np.sum(group_of == group)) for group in GROUPS},
        "images_per_animal_accuracy": group_rows,
        "accuracy_range_percentage_points": range_pp,
        "range_exceeds_5_percentage_points": exceeds_5pp,
        "animal_weighted_training_indicated_by_amendment_8_item_5": weighted_training_indicated,
        "region_groups_already_computed": {
            "status": "exploratory",
            "source": "outputs/cv_primary/analysis/region_accuracy_ci.csv",
            "note": (
                "Region groups already exist in the confirmatory analysis. They are not "
                "the Amendment 8 item 5 groups. Species accuracy by region is not ranked here."
            ),
            "rows": region_rows,
        },
    }
    json_path = args.out_dir / "agreement_groups.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = args.out_dir / "agreement_groups.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "section",
                "model",
                "images_per_animal",
                "n_animals",
                "n_errors",
                "animal_accuracy",
                "ci_low",
                "ci_high",
                "value",
                "note",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "section": "agreement",
                "model": "M0_and_M2",
                "value": n_same,
                "note": f"same prediction, {n_same}/{N_ANIMALS} ({percent_same:.1f}%)",
            }
        )
        writer.writerow(
            {
                "section": "agreement",
                "model": "M0_and_M2",
                "value": kappa,
                "note": "Cohen kappa of the two animal-level calls",
            }
        )
        writer.writerow(
            {
                "section": "agreement",
                "model": "M0_and_M2",
                "value": len(both_wrong),
                "note": "animals misclassified by both networks: " + ",".join(both_wrong),
            }
        )
        for row in group_rows:
            writer.writerow(
                {
                    "section": "images_per_animal",
                    "model": row["model"],
                    "images_per_animal": row["images_per_animal"],
                    "n_animals": row["n_animals"],
                    "n_errors": row["n_errors"],
                    "animal_accuracy": row["animal_accuracy"],
                    "ci_low": row["ci_low"],
                    "ci_high": row["ci_high"],
                    "note": "Amendment 8 item 5",
                }
            )

    match_line = (
        "The three stated figures match the recomputed values."
        if figures_match
        else "The stated figures do not match the recomputed values. Both are recorded below."
    )
    lines = [
        "# Network agreement and images-per-animal groups (labels_v3)",
        "",
        "Amendment 8, items 5 and 6. Scoring uses labels_v3 (185 animals), T = 1,",
        "animal probability equal to the mean image probability, and threshold 0.5.",
        "Predictions are the adjudicated Test 2 runs:",
        "`outputs/cv/M0_adjudicated` and `outputs/cv/M2_adjudicated`.",
        "No names are stored. Animal identifiers are the anonymized study ids.",
        "",
        "## Agreement",
        "",
        "Stated figures:",
        "",
        "- The two networks give the same prediction for 169 of 185 animals (91.4%).",
        "- Cohen's kappa 0.82.",
        "- One single animal is misclassified by both networks.",
        "",
        "Recomputed from the files:",
        "",
        f"- Same prediction: {n_same} of {N_ANIMALS} animals ({percent_same:.1f}%; exact {percent_same:.10f}%).",
        f"- Different predictions: {n_diff} of {N_ANIMALS}.",
        f"- Cohen's kappa of the two animal-level calls: {kappa:.4f} (rounds to {kappa:.2f}).",
        f"- Misclassified by both networks: {len(both_wrong)} animal"
        + ("." if len(both_wrong) == 1 else "s."),
        f"- Animal errors: M0 {len(m0_wrong)}/{N_ANIMALS}, M2 {len(m2_wrong)}/{N_ANIMALS}.",
        "",
        match_line,
        "",
        "## Groups",
        "",
        "In this revision, groups are the Amendment 8 item 5 bins of images per animal:",
        "1, 2-3, and 4 or more. That analysis was specified and had not been written",
        "to an outputs folder. Accuracy below is animal accuracy in each bin.",
        "Intervals are 5000 animal-level bootstrap resamples of the 185 animals,",
        "seed 42. A resample that contains no animal from the bin is dropped for that bin.",
        "",
        f"Animals: 1 image, {int(np.sum(group_of == '1'))}; "
        f"2-3 images, {int(np.sum(group_of == '2-3'))}; "
        f"4 or more, {int(np.sum(group_of == '4 or more'))}.",
        "",
        "| Model | Images per animal | n | Errors | Accuracy [95% CI] |",
        "|---|---|---|---|---|",
    ]
    for row in group_rows:
        lines.append(
            f"| {row['model']} | {row['images_per_animal']} | {row['n_animals']} | "
            f"{row['n_errors']} | {row['animal_accuracy']:.3f} "
            f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}] |"
        )
    lines.extend(
        [
            "",
            "Difference between the highest and lowest group accuracy:",
            "",
            f"- M0: {range_pp['M0']:.2f} percentage points"
            + (" (more than 5)." if exceeds_5pp["M0"] else " (not more than 5)."),
            f"- M2: {range_pp['M2']:.2f} percentage points"
            + (" (more than 5)." if exceeds_5pp["M2"] else " (not more than 5)."),
            "",
        ]
    )
    if weighted_training_indicated:
        lines.append(
            "Amendment 8 item 5 therefore indicates animal-weighted training: "
            "the range exceeds 5 percentage points with both networks."
        )
    else:
        lines.append(
            "Amendment 8 item 5 does not indicate animal-weighted training: "
            "the range does not exceed 5 percentage points with both networks."
        )
    lines.extend(
        [
            "This report does not start that training.",
            "",
            "Station, protocol, and weight were used as header features or matching",
            "variables. They were not the group definition requested with the agreement figures.",
            "",
        ]
    )
    md_path = args.out_dir / "agreement_groups.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {md_path}")
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    print(
        f"agreement: same {n_same}/{N_ANIMALS} ({percent_same:.1f}%), "
        f"kappa {kappa:.4f}, both wrong {len(both_wrong)}, match={figures_match}"
    )


if __name__ == "__main__":
    main()
