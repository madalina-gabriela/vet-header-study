#!/usr/bin/env python3
"""
Test 2 — 5-fold patient-level cross-validation (see PREREGISTRATION.md).

Outer: StratifiedGroupKFold over images, stratified by species, grouped by patient.
Inner: 15% of training patients (stratified) for learning-rate choice, checkpoint
selection, and later temperature / threshold fitting.
Saves per-image logits for the held-out fold (out-of-fold) and for the inner validation set.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader

from architectures import build_architecture, set_training_phase
from dataset_utils import build_patient_records
from experiment_registry import apply_experiment_to_namespace
from train_catdog import seed_everything, train_one_epoch
from transforms_vet import make_transforms
from vet_dataset import VetDicomDataset
from vet_training import evaluate_loader

LABELS = {"Dog": 0, "Cat": 1}


def load_adjudication(adjudication_csv: Path, mapping_file: Path) -> Dict[str, Optional[int]]:
    """Return {anon patient key: label or None (excluded)} for adjudicated patients."""
    mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
    folder_to_anon: Dict[str, str] = {}
    for f in mapping["files"]:
        folder_to_anon[str(Path(f["source_path"]).parent)] = "/".join(f["anon_path"].split("/")[:2])

    decisions: Dict[str, Optional[int]] = {}
    with adjudication_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            verdict = row["adjudicated_species"].strip().capitalize()
            if not verdict:
                raise SystemExit(f"Adjudication incomplete: case {row['case_id']} has no decision.")
            decisions[folder_to_anon[row["source_folder"]]] = LABELS.get(verdict)
    return decisions


def patient_table(data_root: Path, labels: str, adjudication: Dict[str, Optional[int]]) -> List[Tuple[str, int, List[Path]]]:
    patients = []
    for rec in build_patient_records(data_root):
        label: Optional[int] = rec.label
        if labels == "adjudicated" and rec.patient_key in adjudication:
            label = adjudication[rec.patient_key]
        if label is None:
            continue
        patients.append((rec.patient_key, int(label), list(rec.image_paths)))
    return patients


@torch.inference_mode()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    out = [model(x.to(device)).cpu().numpy() for x, _ in loader]
    return np.concatenate(out, axis=0)


def train_one_lr(
    args: argparse.Namespace,
    lr: float,
    train_samples: List[Tuple[Path, int]],
    val_samples: List[Tuple[Path, int]],
    device: torch.device,
) -> Dict[str, Any]:
    seed_everything(args.seed)
    train_t, eval_t = make_transforms(
        args.img_size, augmentation=args.augmentation, resize_mode=args.resize_mode, train_geom=args.train_geom
    )
    cache = Path(args.cache_dir)
    train_loader = DataLoader(
        VetDicomDataset(train_samples, cache, train_t, offline_preprocess=args.offline_preprocess),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        VetDicomDataset(val_samples, cache, eval_t, offline_preprocess=args.offline_preprocess),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )

    model = build_architecture(args.architecture, num_classes=2, fc_dropout=args.fc_dropout, pretrained=args.pretrained).to(device)
    n_cat = sum(y for _, y in train_samples)
    n_dog = len(train_samples) - n_cat
    total = float(len(train_samples))
    weights = torch.tensor([total / (2.0 * max(1, n_dog)), total / (2.0 * max(1, n_cat))], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    set_training_phase(model, args.architecture, "head", finetune_scope=args.finetune_scope)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=args.weight_decay)
    phase, best_f1, best_epoch, best_state, stale = "head", -1.0, 0, None, 0
    history = []
    for epoch in range(1, args.max_epochs + 1):
        if epoch == args.epochs_head + 1:
            phase = "finetune"
            set_training_phase(model, args.architecture, "finetune", finetune_scope=args.finetune_scope)
            optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=args.weight_decay)
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, device, optimizer, criterion,
            max_grad_norm=args.max_grad_norm if phase == "finetune" else 0.0,
        )
        va_loss, va_acc, va_f1 = evaluate_loader(model, val_loader, device, criterion)
        history.append({"epoch": epoch, "phase": phase, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "val_macro_f1": va_f1})
        print(f"    lr={lr:g} [{phase}] epoch {epoch}: train_acc={tr_acc:.3f} val_acc={va_acc:.3f} val_f1={va_f1:.3f}", flush=True)
        if va_f1 > best_f1:
            best_f1, best_epoch, stale = va_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.early_stop_patience:
                break
    model.load_state_dict(best_state)
    return {"lr": lr, "best_val_macro_f1": best_f1, "selected_epoch": best_epoch,
            "state": best_state, "model": model, "history": history, "eval_t": eval_t}


def write_predictions(path: Path, samples: List[Tuple[Path, int]], data_root: Path, logits: np.ndarray, fold: int, split: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "split", "image", "patient", "label", "logit_dog", "logit_cat"])
        for (p, y), (l0, l1) in zip(samples, logits):
            rel = p.relative_to(data_root).as_posix()
            w.writerow([fold, split, rel, "/".join(rel.split("/")[:2]), y, f"{l0:.6f}", f"{l1:.6f}"])


def run_fold(args: argparse.Namespace, fold: int, train_p, test_p, device: torch.device) -> None:
    fold_dir = Path(args.out_dir) / f"fold_{fold}"
    if (fold_dir / "fold_summary.json").exists() and not args.overwrite:
        print(f"fold {fold}: already done, skipping")
        return
    fold_dir.mkdir(parents=True, exist_ok=True)

    tr_keys = [k for k, _, _ in train_p]
    tr_labels = [y for _, y, _ in train_p]
    inner_train_keys, inner_val_keys = train_test_split(
        tr_keys, test_size=args.inner_val_size, stratify=tr_labels, random_state=args.seed + fold
    )
    by_key = {k: (y, imgs) for k, y, imgs in train_p}
    expand = lambda keys: [(p, by_key[k][0]) for k in keys for p in by_key[k][1]]
    inner_train, inner_val = expand(inner_train_keys), expand(inner_val_keys)
    held_out = [(p, y) for _, y, imgs in test_p for p in imgs]
    print(f"fold {fold}: inner-train {len(inner_train_keys)} pt / val {len(inner_val_keys)} pt / held-out {len(test_p)} pt", flush=True)

    t0 = time.perf_counter()
    runs = [train_one_lr(args, lr, inner_train, inner_val, device) for lr in args.lrs]
    best = max(runs, key=lambda r: r["best_val_macro_f1"])
    elapsed = time.perf_counter() - t0

    eval_ds = lambda s: DataLoader(
        VetDicomDataset(s, Path(args.cache_dir), best["eval_t"], offline_preprocess=args.offline_preprocess),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )
    root = Path(args.data_root)
    write_predictions(fold_dir / "oof_images.csv", held_out, root, predict_logits(best["model"], eval_ds(held_out), device), fold, "held_out")
    write_predictions(fold_dir / "inner_val_images.csv", inner_val, root, predict_logits(best["model"], eval_ds(inner_val), device), fold, "inner_val")
    torch.save({"model_state_dict": best["state"], "architecture": args.architecture, "lr": best["lr"],
                "fc_dropout": args.fc_dropout, "img_size": args.img_size}, fold_dir / "best_model.pt")

    summary = {
        "fold": fold,
        "experiment": args.experiment_code,
        "labels": args.labels,
        "lr_selected": best["lr"],
        "per_lr": [{"lr": r["lr"], "best_val_macro_f1": r["best_val_macro_f1"], "selected_epoch": r["selected_epoch"],
                    "history": r["history"]} for r in runs],
        "n_patients": {"inner_train": len(inner_train_keys), "inner_val": len(inner_val_keys), "held_out": len(test_p)},
        "n_images": {"inner_train": len(inner_train), "inner_val": len(inner_val), "held_out": len(held_out)},
        "inner_val_patients": sorted(inner_val_keys),
        "held_out_patients": sorted(k for k, _, _ in test_p),
        "seconds": round(elapsed, 1),
    }
    (fold_dir / "fold_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"fold {fold}: lr={best['lr']:g}, val_f1={best['best_val_macro_f1']:.3f}, {elapsed / 60:.1f} min", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, choices=("M0", "M2"))
    p.add_argument("--labels", required=True, choices=("adjudicated", "folder"))
    p.add_argument("--data_root", default="/home/miorga/Doctorat/vet_dataset_anon")
    p.add_argument("--adjudication_csv", type=Path, default=Path("/home/miorga/Doctorat/private/adjudication_sheet.csv"))
    p.add_argument("--mapping_file", type=Path, default=Path("/home/miorga/Doctorat/private/anon_dicom_mapping.json"))
    p.add_argument("--out_dir", default="")
    p.add_argument("--cache_dir", default=str(Path(__file__).resolve().parent / "cache_dicom_uint8_anon"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--only_fold", type=int, default=-1, help="Run a single fold (for resuming or parallel runs).")
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-4, 3e-4])
    p.add_argument("--inner_val_size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_epochs", type=int, default=50)
    p.add_argument("--epochs_head", type=int, default=5)
    p.add_argument("--early_stop_patience", type=int, default=10)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--fc_dropout", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Tiny run (few patients, 2 epochs) to test the pipeline.")
    p.add_argument("--allow_before_adjudication", action="store_true",
                   help="Override the pre-registered order (adjudication before CV). Not for reported results.")
    args = p.parse_args()
    apply_experiment_to_namespace(args)
    torch.set_num_threads(args.threads)

    sheet_done = False
    if args.adjudication_csv.exists():
        with args.adjudication_csv.open(encoding="utf-8") as fh:
            sheet_done = all(r["adjudicated_species"].strip() for r in csv.DictReader(fh))
    if not (args.smoke or sheet_done or args.allow_before_adjudication):
        raise SystemExit("Pre-registration: adjudicate the discordant patients before running cross-validation.")
    adjudication = load_adjudication(args.adjudication_csv, args.mapping_file) if args.labels == "adjudicated" else {}

    patients = patient_table(Path(args.data_root), args.labels, adjudication)
    if args.smoke:
        rng = np.random.RandomState(0)
        dogs = [x for x in patients if x[1] == 0]
        cats = [x for x in patients if x[1] == 1]
        patients = [dogs[i] for i in rng.choice(len(dogs), 12, replace=False)] + [cats[i] for i in rng.choice(len(cats), 12, replace=False)]
        args.max_epochs, args.epochs_head, args.lrs = 2, 1, args.lrs[:1]
    if not args.out_dir:
        tag = "smoke" if args.smoke else args.labels
        args.out_dir = str(Path(__file__).resolve().parent / "outputs" / "cv" / f"{args.experiment_code}_{tag}")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    img_patient = [k for k, _, imgs in patients for _ in imgs]
    img_label = [y for _, y, imgs in patients for _ in imgs]
    by_key = {k: (k, y, imgs) for k, y, imgs in patients}
    outer = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    device = torch.device("cpu")

    folds = []
    for fold, (tr_idx, te_idx) in enumerate(outer.split(np.zeros(len(img_label)), img_label, groups=img_patient)):
        tr_keys = sorted({img_patient[i] for i in tr_idx})
        te_keys = sorted({img_patient[i] for i in te_idx})
        assert not set(tr_keys) & set(te_keys)
        folds.append((fold, [by_key[k] for k in tr_keys], [by_key[k] for k in te_keys]))

    (Path(args.out_dir) / "folds.json").write_text(json.dumps(
        {"experiment": args.experiment_code, "labels": args.labels, "n_patients": len(patients),
         "excluded_patients": sum(1 for v in adjudication.values() if v is None),
         "folds": [{"fold": f, "held_out": [k for k, _, _ in te]} for f, _, te in folds]}, indent=2), encoding="utf-8")

    for fold, train_p, test_p in folds:
        if args.only_fold in (-1, fold):
            run_fold(args, fold, train_p, test_p, device)
            if args.smoke:
                break


if __name__ == "__main__":
    main()
