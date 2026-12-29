#!/usr/bin/env python3
"""
Dog-cat matched-pair analysis (PREREGISTRATION.md, Amendment 8, item 4; reviewer point R3.4).

Question: do M2 and M0 still distinguish species when the dog and the cat have similar
weight, or similar exposure?

Pairs are chosen from header values only. Animal weight, kVp and exposure are the median
of the animal's images, read with the same DICOM fields as header_baselines.py:
PatientWeight, KVP, ExposureInuAs. The Exposure tag is not present in this cohort.

Matching is 1:1 without replacement. Among maximum-cardinality matchings, the selected
matching minimises the sum of pair distances (closeness). Distances:
  weight:   |log(weight_dog / weight_cat)|
  exposure: |kVp_dog - kVp_cat| / 5 + |log(exposure_dog / exposure_cat)| / log(1.25)
The same pairs are scored for M0 and M2. Animal probability is the mean image
probability at T = 1; the image logit is logit_cat - logit_dog. Temperature is not refit.

H1 is the existing header baseline: kVp, log(ExposureInuAs) and ProtocolName, fitted
out of fold as in header_baselines.py. Intervals are 5000 bootstrap resamples, seed 42:
pairs after matching, animals before matching. Error counts are animal-level
misclassifications at T = 1 and threshold 0.5, scored on labels_v3.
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
from scipy.optimize import linear_sum_assignment

from header_baselines import load_label_file, read_header, run as run_header
from label_matrix import auc
from selective_calibration import sigmoid

SCRIPT_DIR = Path(__file__).resolve().parent
N_BOOT = 5000
SEED = 42
WEIGHT_RATIO = 1.25
KV_DIFF = 5.0
EXPOSURE_RATIO = 1.25
CARDINALITY_BONUS = 1_000.0
INELIGIBLE_COST = 1_000_000.0


def load_oof_animal_probs(run_dir: Path, labels: dict[str, int]) -> dict[str, float]:
    """Mean image P(cat) at T = 1 from each fold's held-out oof_images.csv."""
    image_probs: dict[str, list[float]] = defaultdict(list)
    seen_patients: set[str] = set()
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
                image_probs[patient].append(float(sigmoid(logit)))
                seen_patients.add(patient)
    missing = sorted(set(labels) - seen_patients)
    extra = sorted(seen_patients - set(labels))
    if missing or extra:
        raise SystemExit(f"{run_dir}: animals differ from labels_v3 (missing {missing}, extra {extra}).")
    return {patient: float(np.mean(values)) for patient, values in image_probs.items()}


def image_paths_for(anon_root: Path, animal: str) -> list[Path]:
    folder = anon_root / animal
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.name.startswith("im_"))


def header_field_notes(anon_root: Path, animals: list[str]) -> dict:
    """Record which project fields are present. Does not invent tag names."""
    notes = {
        "PatientWeight_images": 0,
        "KVP_images": 0,
        "ExposureInuAs_images": 0,
        "Exposure_images": 0,
        "n_images": 0,
        "Exposure_present": False,
        "fields_used": {
            "weight": "PatientWeight",
            "kvp": "KVP",
            "exposure": "ExposureInuAs",
            "protocol": "ProtocolName",
        },
    }
    for animal in animals:
        for path in image_paths_for(anon_root, animal):
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            notes["n_images"] += 1
            if getattr(ds, "PatientWeight", None) not in (None, ""):
                notes["PatientWeight_images"] += 1
            if getattr(ds, "KVP", None) not in (None, ""):
                notes["KVP_images"] += 1
            if getattr(ds, "ExposureInuAs", None) not in (None, ""):
                notes["ExposureInuAs_images"] += 1
            if "Exposure" in ds and getattr(ds, "Exposure", None) not in (None, ""):
                notes["Exposure_images"] += 1
                notes["Exposure_present"] = True
    notes["Exposure_ambiguous"] = (not notes["Exposure_present"]) and notes["ExposureInuAs_images"] == notes["n_images"]
    notes["Exposure_note"] = (
        "The DICOM tag Exposure is absent on every image of the 185 animals. "
        "Exposure matching and H1 use ExposureInuAs, the field already used by "
        "header_baselines.py, header_audit.py and the preregistration."
        if notes["Exposure_ambiguous"]
        else "Exposure and ExposureInuAs were both inspected."
    )
    return notes


def animal_header_values(anon_root: Path, animals: list[str]) -> dict[str, dict]:
    values = {}
    for animal in animals:
        weights, kvps, exposures = [], [], []
        n_images = 0
        for path in image_paths_for(anon_root, animal):
            n_images += 1
            header = read_header(path)
            if header["weight"] is not None:
                weights.append(header["weight"])
            if header["kvp"] is not None:
                kvps.append(header["kvp"])
            if header["exposure"] is not None:
                exposures.append(header["exposure"])
        if n_images == 0:
            raise SystemExit(f"No anonymized DICOM images for {animal}.")
        values[animal] = {
            "n_images": n_images,
            "weight": float(np.median(weights)) if weights else None,
            "kvp": float(np.median(kvps)) if kvps else None,
            "exposure": float(np.median(exposures)) if exposures else None,
            "n_weight_images": len(weights),
            "n_kvp_images": len(kvps),
            "n_exposure_images": len(exposures),
        }
    return values


def ratio(a: float, b: float) -> float:
    lo, hi = (a, b) if a <= b else (b, a)
    return hi / lo


def weight_eligible(dog: dict, cat: dict) -> bool:
    return dog["weight"] is not None and cat["weight"] is not None and ratio(dog["weight"], cat["weight"]) <= WEIGHT_RATIO


def exposure_eligible(dog: dict, cat: dict) -> bool:
    if None in (dog["kvp"], cat["kvp"], dog["exposure"], cat["exposure"]):
        return False
    return abs(dog["kvp"] - cat["kvp"]) <= KV_DIFF and ratio(dog["exposure"], cat["exposure"]) <= EXPOSURE_RATIO


def weight_distance(dog: dict, cat: dict) -> float:
    return abs(math.log(dog["weight"] / cat["weight"]))


def exposure_distance(dog: dict, cat: dict) -> float:
    kv = abs(dog["kvp"] - cat["kvp"]) / KV_DIFF
    exp = abs(math.log(dog["exposure"] / cat["exposure"])) / math.log(EXPOSURE_RATIO)
    return kv + exp


def match_pairs(
    dogs: list[str],
    cats: list[str],
    headers: dict[str, dict],
    eligible,
    distance,
) -> list[tuple[str, str, float]]:
    """Maximum-cardinality matching; ties broken by minimum total pair distance.

    Dummy columns allow any animal to remain unmatched. An eligible match costs
    distance - CARDINALITY_BONUS, so every extra pair is preferred to any closeness
    gain among the allowed distances (each eligible distance is at most 2).
    Animal identifiers are sorted so the assignment is deterministic.
    """
    dogs = sorted(dogs)
    cats = sorted(cats)
    n_d, n_c = len(dogs), len(cats)
    if n_d == 0 or n_c == 0:
        return []
    cost = np.zeros((n_d, n_c + n_d), dtype=float)
    cost[:, :n_c] = INELIGIBLE_COST
    dist = {}
    for i, dog in enumerate(dogs):
        for j, cat in enumerate(cats):
            if eligible(headers[dog], headers[cat]):
                d = float(distance(headers[dog], headers[cat]))
                dist[(dog, cat)] = d
                cost[i, j] = d - CARDINALITY_BONUS
    row_ind, col_ind = linear_sum_assignment(cost)
    pairs = []
    for i, j in zip(row_ind, col_ind):
        if j < n_c and cost[i, j] < INELIGIBLE_COST / 2:
            dog, cat = dogs[i], cats[j]
            pairs.append((dog, cat, dist[(dog, cat)]))
    pairs.sort()
    used_dogs = [p[0] for p in pairs]
    used_cats = [p[1] for p in pairs]
    if len(used_dogs) != len(set(used_dogs)) or len(used_cats) != len(set(used_cats)):
        raise SystemExit("Matching reused an animal.")
    return pairs


def accuracy(scores: np.ndarray, y: np.ndarray) -> float:
    return float(((scores >= 0.5) == (y == 1)).mean())


def n_errors(scores: np.ndarray, y: np.ndarray) -> int:
    """Animal-level misclassifications at T = 1, threshold 0.5."""
    return int(((scores >= 0.5) != (y == 1)).sum())


def percentile_ci(values: np.ndarray) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def score_metrics(scores: np.ndarray, y: np.ndarray, with_accuracy: bool) -> dict:
    out = {"auc": auc(scores, y), "n": int(len(y)), "n_cats": int(y.sum())}
    if with_accuracy:
        out["accuracy"] = accuracy(scores, y)
        out["n_errors"] = n_errors(scores, y)
    return out


def bootstrap_animals(score_map: dict[str, np.ndarray], y: np.ndarray, n_boot: int, seed: int,
                      accuracy_keys: set[str]) -> dict[str, dict]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    result = {}
    for name, scores in score_map.items():
        point = score_metrics(scores, y, name in accuracy_keys)
        boot_auc = np.array([auc(scores[i], y[i]) for i in idx])
        point["auc_ci"] = percentile_ci(boot_auc)
        if name in accuracy_keys:
            boot_acc = np.array([accuracy(scores[i], y[i]) for i in idx])
            point["accuracy_ci"] = percentile_ci(boot_acc)
        result[name] = point
    return result


def bootstrap_pairs(score_map: dict[str, np.ndarray], y: np.ndarray, n_pairs: int, n_boot: int,
                    seed: int, accuracy_keys: set[str]) -> dict[str, dict]:
    """Resample pairs. Arrays are ordered [dog_1, cat_1, dog_2, cat_2, ...]."""
    if len(y) != 2 * n_pairs:
        raise SystemExit("Paired arrays are not two animals per pair.")
    rng = np.random.default_rng(seed)
    pair_idx = rng.integers(0, n_pairs, size=(n_boot, n_pairs))
    result = {}
    for name, scores in score_map.items():
        point = score_metrics(scores, y, name in accuracy_keys)
        boot_auc = np.empty(n_boot)
        boot_acc = np.empty(n_boot) if name in accuracy_keys else None
        for b, chosen in enumerate(pair_idx):
            animals = np.column_stack((2 * chosen, 2 * chosen + 1)).ravel()
            boot_auc[b] = auc(scores[animals], y[animals])
            if boot_acc is not None:
                boot_acc[b] = accuracy(scores[animals], y[animals])
        point["auc_ci"] = percentile_ci(boot_auc)
        if boot_acc is not None:
            point["accuracy_ci"] = percentile_ci(boot_acc)
        result[name] = point
    return result


def species_median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def complete_series(animals: list[str], series: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {name: vals for name, vals in series.items() if all(a in vals for a in animals)}


def paired_arrays(pairs: list[tuple[str, str, float]], labels: dict[str, int],
                  series: dict[str, dict[str, float]]) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    animals = []
    for dog, cat, _ in pairs:
        animals.extend([dog, cat])
    y = np.array([labels[a] for a in animals], dtype=int)
    usable = complete_series(animals, series)
    scores = {name: np.array([vals[a] for a in animals], dtype=float) for name, vals in usable.items()}
    return y, scores, animals


def eligible_arrays(animals: list[str], labels: dict[str, int],
                    series: dict[str, dict[str, float]]) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    animals = sorted(animals)
    y = np.array([labels[a] for a in animals], dtype=int)
    usable = complete_series(animals, series)
    scores = {name: np.array([vals[a] for a in animals], dtype=float) for name, vals in usable.items()}
    return y, scores, animals


def fmt_ci(value: float, ci: list[float], signed: bool = False) -> str:
    if signed:
        return f"{value:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
    return f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def contains(ci: list[float], value: float) -> bool:
    return ci[0] <= value <= ci[1]


def interpret_auc(ci: list[float]) -> str:
    if contains(ci, 0.5):
        return "no difference detected"
    return "interval excludes 0.5"


def analysis_block(
    name: str,
    labels: dict[str, int],
    headers: dict[str, dict],
    series: dict[str, dict[str, float]],
    value_keys: tuple[str, ...],
    eligible,
    distance,
    n_boot: int,
    seed: int,
) -> dict:
    usable = []
    excluded = []
    for animal in sorted(labels):
        if all(headers[animal][key] is not None for key in value_keys):
            usable.append(animal)
        else:
            excluded.append(animal)
    usable_dogs = [a for a in usable if labels[a] == 0]
    usable_cats = [a for a in usable if labels[a] == 1]
    pairs = match_pairs(usable_dogs, usable_cats, headers, eligible, distance)
    paired_dogs = [p[0] for p in pairs]
    paired_cats = [p[1] for p in pairs]

    def medians(animal_ids: list[str]) -> dict:
        out = {}
        for key in value_keys:
            dog_vals = [headers[a][key] for a in animal_ids if labels[a] == 0]
            cat_vals = [headers[a][key] for a in animal_ids if labels[a] == 1]
            out[key] = {
                "dog": species_median(dog_vals),
                "cat": species_median(cat_vals),
                "n_dog": len(dog_vals),
                "n_cat": len(cat_vals),
            }
        return out

    accuracy_keys = {"M2", "M0"}
    y_before, scores_before, _ = eligible_arrays(usable, labels, series)
    before = bootstrap_animals(scores_before, y_before, n_boot, seed, accuracy_keys)
    y_after, scores_after, _ = paired_arrays(pairs, labels, series)
    after = bootstrap_pairs(scores_after, y_after, len(pairs), n_boot, seed, accuracy_keys)

    # A header score missing on some animals is evaluated on the animals that have it.
    # Pair bootstrap is kept only when every pair is complete for that score.
    for key in ("weight", "kvp", "exposure"):
        if key in before or key not in series:
            continue
        before_ids = [a for a in usable if a in series[key]]
        if len({labels[a] for a in before_ids}) == 2:
            y_b, sc_b, _ = eligible_arrays(before_ids, labels, {key: series[key]})
            before[key] = bootstrap_animals(sc_b, y_b, n_boot, seed, set())[key]
            before[key]["restricted_to_animals_with_value"] = True
        complete_pairs = [p for p in pairs if p[0] in series[key] and p[1] in series[key]]
        if complete_pairs and len(complete_pairs) == len(pairs):
            y_a, sc_a, _ = paired_arrays(complete_pairs, labels, {key: series[key]})
            after[key] = bootstrap_pairs(sc_a, y_a, len(complete_pairs), n_boot, seed, set())[key]
        elif complete_pairs:
            y_a, sc_a, _ = paired_arrays(complete_pairs, labels, {key: series[key]})
            after[key] = bootstrap_pairs(sc_a, y_a, len(complete_pairs), n_boot, seed, set())[key]
            after[key]["n_pairs_with_value"] = len(complete_pairs)

    distances = [p[2] for p in pairs]
    return {
        "name": name,
        "n_animals_labels_v3": len(labels),
        "n_eligible": len(usable),
        "n_eligible_dogs": len(usable_dogs),
        "n_eligible_cats": len(usable_cats),
        "n_excluded_missing": len(excluded),
        "n_excluded_missing_dogs": sum(1 for a in excluded if labels[a] == 0),
        "n_excluded_missing_cats": sum(1 for a in excluded if labels[a] == 1),
        "n_pairs": len(pairs),
        "n_paired_animals": 2 * len(pairs),
        "n_eligible_unpaired_dogs": len(usable_dogs) - len(paired_dogs),
        "n_eligible_unpaired_cats": len(usable_cats) - len(paired_cats),
        "pair_distance_sum": float(sum(distances)) if distances else 0.0,
        "pair_distance_mean": float(np.mean(distances)) if distances else None,
        "pair_distance_max": float(max(distances)) if distances else None,
        "medians_before": medians(usable),
        "medians_after": medians(paired_dogs + paired_cats),
        "before": before,
        "after": after,
        "pairs": [{"dog": d, "cat": c, "distance": dist} for d, c, dist in pairs],
    }


def write_report(path: Path, payload: dict) -> None:
    lines = [
        "# Dog-cat matched pairs (labels_v3, T = 1)",
        "",
        "Amendment 8, item 4. Pairs use header values only. Animal probability is the mean",
        "image probability from held-out `oof_images.csv`. H1 is the existing out-of-fold",
        "header score (kVp, log ExposureInuAs, ProtocolName).",
        "",
        f"Header fields: weight `{payload['header_fields']['fields_used']['weight']}`, "
        f"kVp `{payload['header_fields']['fields_used']['kvp']}`, "
        f"exposure `{payload['header_fields']['fields_used']['exposure']}`.",
        payload["header_fields"]["Exposure_note"],
        "",
        "Closeness: weight pairs minimise the sum of `|log(weight_dog / weight_cat)|`;",
        "exposure pairs minimise the sum of `|ΔkVp| / 5 + |log(exposure_dog / exposure_cat)| / log(1.25)`.",
        "The matching first maximises the number of pairs. The same pairs are used for M0 and M2.",
        "",
        "An interval that contains 0.5 is reported as no difference detected.",
        "",
    ]
    for block in (payload["weight_matching"], payload["exposure_matching"]):
        lines += [
            f"## {block['name']}",
            "",
            f"- Eligible animals: {block['n_eligible']} "
            f"({block['n_eligible_dogs']} dogs, {block['n_eligible_cats']} cats).",
            f"- Excluded for missing values: {block['n_excluded_missing']} "
            f"({block['n_excluded_missing_dogs']} dogs, {block['n_excluded_missing_cats']} cats).",
            f"- Pairs: {block['n_pairs']}. Unpaired eligible: "
            f"{block['n_eligible_unpaired_dogs']} dogs, {block['n_eligible_unpaired_cats']} cats.",
            f"- Mean pair distance: {block['pair_distance_mean']:.4f}; "
            f"maximum pair distance: {block['pair_distance_max']:.4f}.",
            f"- Errors among paired animals: M2 {block['after']['M2']['n_errors']}/{block['after']['M2']['n']}, "
            f"M0 {block['after']['M0']['n_errors']}/{block['after']['M0']['n']}.",
            f"- Errors among eligible animals: M2 {block['before']['M2']['n_errors']}/{block['before']['M2']['n']}, "
            f"M0 {block['before']['M0']['n_errors']}/{block['before']['M0']['n']}.",
            "",
            "| Quantity | Before, dogs | Before, cats | After, dogs | After, cats |",
            "|---|---|---|---|---|",
        ]
        for key, label in (("weight", "Weight (kg)"), ("kvp", "kVp"), ("exposure", "ExposureInuAs")):
            if key not in block["medians_before"]:
                continue
            b, a = block["medians_before"][key], block["medians_after"][key]
            lines.append(
                f"| {label} median | {b['dog']:.3g} (n={b['n_dog']}) | {b['cat']:.3g} (n={b['n_cat']}) | "
                f"{a['dog']:.3g} (n={a['n_dog']}) | {a['cat']:.3g} (n={a['n_cat']}) |"
            )
        lines += [
            "",
            "| Score | Set | AUC [95% CI] | Accuracy [95% CI] | AUC note |",
            "|---|---|---|---|---|",
        ]
        for score in ("M2", "M0", "weight", "H1_M2", "H1_M0", "kvp", "exposure"):
            if score not in block["before"]:
                continue
            for set_name, metrics in (("eligible, before matching", block["before"][score]),
                                      ("paired, after matching", block["after"][score])):
                acc = fmt_ci(metrics["accuracy"], metrics["accuracy_ci"]) if "accuracy" in metrics else "—"
                lines.append(
                    f"| {score} | {set_name} | {fmt_ci(metrics['auc'], metrics['auc_ci'])} | "
                    f"{acc} | {interpret_auc(metrics['auc_ci'])} |"
                )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def attach_extra_medians(block: dict, labels: dict[str, int], headers: dict[str, dict],
                         usable: list[str], paired: list[str]) -> None:
    for key in ("weight", "kvp", "exposure"):
        if key in block["medians_before"]:
            continue
        def collect(ids, key=key):
            dog_vals = [headers[a][key] for a in ids if labels[a] == 0 and headers[a][key] is not None]
            cat_vals = [headers[a][key] for a in ids if labels[a] == 1 and headers[a][key] is not None]
            return {
                "dog": species_median(dog_vals),
                "cat": species_median(cat_vals),
                "n_dog": len(dog_vals),
                "n_cat": len(cat_vals),
            }
        block["medians_before"][key] = collect(usable)
        block["medians_after"][key] = collect(paired)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_dir", type=Path, default=SCRIPT_DIR / "outputs" / "cv")
    ap.add_argument("--anon_root", type=Path, default=Path("/home/miorga/Doctorat/vet_dataset_anon"))
    ap.add_argument("--labels_file", type=Path, default=SCRIPT_DIR / "outputs" / "labels" / "labels_v3.csv")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "matched_pairs_labels_v3")
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    labels = load_label_file(args.labels_file)
    if len(labels) != 185 or sum(v == 0 for v in labels.values()) != 106 or sum(v == 1 for v in labels.values()) != 79:
        raise SystemExit("labels_v3 scored cohort is not 185 animals, 106 dogs and 79 cats.")
    animals = sorted(labels)

    headers = animal_header_values(args.anon_root, animals)
    field_notes = header_field_notes(args.anon_root, animals)

    m2 = load_oof_animal_probs(args.cv_dir / "M2_adjudicated", labels)
    m0 = load_oof_animal_probs(args.cv_dir / "M0_adjudicated", labels)

    h1_m2 = run_header(args.cv_dir / "M2_adjudicated", args.anon_root, args.n_boot, args.seed,
                       header_levels=("H1",), labels_file=args.labels_file)
    h1_m0 = run_header(args.cv_dir / "M0_adjudicated", args.anon_root, args.n_boot, args.seed,
                       header_levels=("H1",), labels_file=args.labels_file)
    h1_m2_scores = {p: h1_m2["patient_probs"]["H1"][i] for i, p in enumerate(h1_m2["patients"])}
    h1_m0_scores = {p: h1_m0["patient_probs"]["H1"][i] for i, p in enumerate(h1_m0["patients"])}
    if set(h1_m2_scores) != set(labels) or set(h1_m0_scores) != set(labels):
        raise SystemExit("H1 animals differ from labels_v3.")

    series = {
        "M2": m2,
        "M0": m0,
        "H1_M2": h1_m2_scores,
        "H1_M0": h1_m0_scores,
    }
    # Header scores used as ranking variables. Missing values stay out of that analysis.
    for key in ("weight", "kvp", "exposure"):
        series[key] = {a: headers[a][key] for a in animals if headers[a][key] is not None}

    weight_block = analysis_block(
        "Weight matching (ratio at most 1.25)",
        labels, headers, series, ("weight",), weight_eligible, weight_distance,
        args.n_boot, args.seed,
    )
    exposure_block = analysis_block(
        "Exposure matching (|ΔkVp| at most 5 and exposure ratio at most 1.25)",
        labels, headers, series, ("kvp", "exposure"), exposure_eligible, exposure_distance,
        args.n_boot, args.seed,
    )

    weight_usable = [a for a in animals if headers[a]["weight"] is not None]
    weight_paired = [p["dog"] for p in weight_block["pairs"]] + [p["cat"] for p in weight_block["pairs"]]
    attach_extra_medians(weight_block, labels, headers, weight_usable, weight_paired)
    exposure_usable = [a for a in animals if headers[a]["kvp"] is not None and headers[a]["exposure"] is not None]
    exposure_paired = [p["dog"] for p in exposure_block["pairs"]] + [p["cat"] for p in exposure_block["pairs"]]
    attach_extra_medians(exposure_block, labels, headers, exposure_usable, exposure_paired)

    # Pair files stay under outputs/ and use the already anonymized animal keys.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "labels_file": str(args.labels_file.name),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "temperature": 1.0,
        "header_fields": field_notes,
        "h1_definition": "kVp, log(ExposureInuAs), ProtocolName; out-of-fold patient mean probability",
        "h1_auc_full_cohort": {
            "M2_adjudicated": h1_m2["arms"]["H1"]["auc"],
            "M0_adjudicated": h1_m0["arms"]["H1"]["auc"],
        },
        "closeness": {
            "weight": "|log(weight_dog / weight_cat)|; matching minimises the sum over pairs",
            "exposure": "|kVp_dog - kVp_cat| / 5 + |log(exposure_dog / exposure_cat)| / log(1.25); matching minimises the sum over pairs",
        },
        "weight_matching": weight_block,
        "exposure_matching": exposure_block,
    }
    (args.out_dir / "matched_pairs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(args.out_dir / "matched_pairs.md", payload)
    with (args.out_dir / "weight_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dog", "cat", "distance"])
        w.writeheader()
        w.writerows(weight_block["pairs"])
    with (args.out_dir / "exposure_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dog", "cat", "distance"])
        w.writeheader()
        w.writerows(exposure_block["pairs"])
    print((args.out_dir / "matched_pairs.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
