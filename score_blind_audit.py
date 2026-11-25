#!/usr/bin/env python3
"""
Score the blind label audit (PREREGISTRATION.md, Amendments 1-3) after re-adjudication.

Reads the private key, the frozen image-only answers and the re-adjudication sheet, and writes
aggregate results only (no case or patient identifiers) to the repository.
"""
from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path

from scipy.stats import beta

SCRIPT_DIR = Path(__file__).resolve().parent
PRIVATE = Path("/home/miorga/Doctorat/private")


def cp_upper_one_sided(k: int, n: int, alpha: float = 0.05) -> float:
    return 1.0 if k >= n else float(beta.ppf(1 - alpha, k + 1, n - k))


def stratified_zero_bound(pop: dict[str, int], n: dict[str, int], alpha: float = 0.05) -> tuple[int, float]:
    """Largest total number of errors in the pool still compatible (P >= alpha) with zero errors in every
    stratum sample, sampling without replacement within strata."""
    (a, b) = pop
    best = 0
    for da in range(pop[a] - n[a] + 1):
        pa = comb(pop[a] - da, n[a]) / comb(pop[a], n[a])
        if pa < alpha:
            break
        for db in range(pop[b] - n[b] + 1):
            if pa * comb(pop[b] - db, n[b]) / comb(pop[b], n[b]) < alpha:
                break
            best = max(best, da + db)
    return best, best / (pop[a] + pop[b])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key", type=Path, default=PRIVATE / "blind_audit_KEY_do_not_share.csv")
    ap.add_argument("--answers", type=Path, default=PRIVATE / "blind_audit_responses_frozen_2026-11-25.csv")
    ap.add_argument("--readjudication", type=Path, default=PRIVATE / "blind_audit_readjudication_sheet.csv")
    ap.add_argument("--pool", type=str, default="Cat=67,Dog=86")
    ap.add_argument("--out_dir", type=Path, default=SCRIPT_DIR / "outputs" / "blind_audit")
    args = ap.parse_args()

    key = {r["case_id"]: r for r in csv.DictReader(args.key.open(encoding="utf-8"))}
    ans = {r["case_id"]: r["reviewer_species"].strip().lower() for r in csv.DictReader(args.answers.open(encoding="utf-8"))}
    final = {r["case_id"]: r["final_species"].strip().lower() for r in csv.DictReader(args.readjudication.open(encoding="utf-8"))}
    pool = {k: int(v) for k, v in (x.split("=") for x in args.pool.split(","))}

    res = {}
    for set_name, col in (("random_sample", "in_random_sample"), ("flagged_set", "in_flagged_set")):
        cases = [c for c, r in key.items() if r[col] == "yes"]
        folder = {c: key[c]["folder_species"].lower() for c in cases}
        undecided = [c for c in cases if ans[c] == "cannot decide"]
        disagree = [c for c in cases if ans[c] not in ("cannot decide", folder[c])]
        missing = [c for c in disagree if not final.get(c)]
        if missing:
            raise SystemExit(f"Re-adjudication missing for {len(missing)} case(s).")
        confirmed = [c for c in disagree if final[c] != folder[c]]
        per_species = {s: sum(folder[c] == s.lower() for c in cases) for s in pool}
        per_species_decided = {s: sum(folder[c] == s.lower() and c not in undecided for c in cases) for s in pool}
        res[set_name] = {
            "n": len(cases), "per_species": per_species, "agree_image_only": len(cases) - len(disagree) - len(undecided),
            "cannot_decide": len(undecided), "disagree_image_only": len(disagree),
            "confirmed_label_errors": len(confirmed), "image_only_misreads": len(disagree) - len(confirmed),
            "per_species_decided": per_species_decided,
        }

    rs = res["random_sample"]
    if rs["confirmed_label_errors"] == 0:
        for variant, n in (("all_sampled", rs["per_species"]), ("cannot_decide_excluded", rs["per_species_decided"])):
            errs, frac = stratified_zero_bound(pool, n)
            rs[f"stratified_upper_bound_{variant}"] = {"errors": errs, "pool": sum(pool.values()), "fraction": frac,
                                                        "n_per_stratum": n}
    fs = res["flagged_set"]
    fs["precision_upper_one_sided_95"] = cp_upper_one_sided(fs["confirmed_label_errors"], fs["n"])
    decided = sum(r["n"] - r["cannot_decide"] for r in res.values()) - 1  # one patient is in both sets
    misreads = sum(r["image_only_misreads"] for r in res.values())
    res["image_only_reading"] = {"decided_cases": decided, "misreads": misreads}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(res, (args.out_dir / "blind_audit_results.json").open("w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
