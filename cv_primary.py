#!/usr/bin/env python3
"""Confirmatory animal-level cross-validation for M0, M1, and M2.

The repetition count is fixed at three (rep 0, 1, 2; seeds 42+rep) and is not
a command-line option. This entry point trains only M0, M2, and M1, in the
order given on the command line. It does not train M3–M10.

write-folds reads the local adjudication sheet and writes folds_rep{r}.json.
train loads those files and does not read the sheet. The fold assignment stays
the one stratified by y_adjudicated. --train_label selects the loss, the
internal-validation macro-F1, and the class weights: y_adjudicated (default)
or y_folder. Both labels are written with the predictions.

Declared Colab run (repetition 0 only), after mounting Drive and cd to this
directory:

    PYTHONHASHSEED=42 python cv_primary.py train --rep 0 --configs M0 M2 M1 \\
        --data_root /content/drive/MyDrive/vet_dataset_anon \\
        --out_dir outputs/cv_primary

Folder-label run (Amendment 8, item 9). Use a new output folder. Do not point
--out_dir at the Drive folder that already holds the adjudicated runs:

    PYTHONHASHSEED=42 python cv_primary.py train --rep 0 --configs M0 M2 \\
        --train_label y_folder \\
        --data_root /content/drive/MyDrive/vet_dataset_anon \\
        --out_dir /content/drive/MyDrive/cv_primary_folder

Animal-weighted training (Amendment 8, item 5). Same labels, folds, seeds, and
learning rates as the adjudicated runs. A10 stays a cat during training.
Default output folder: outputs/cv_primary_animal_weight.

    PYTHONHASHSEED=42 python cv_primary.py train --rep 0 --configs M0 M2 \\
        --image_weight animal \\
        --data_root /content/drive/MyDrive/vet_dataset_anon
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pydicom
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader

from architectures import build_architecture, set_training_phase
from dataset_utils import (
    LABEL_CAT,
    LABEL_DOG,
    anonymize_patient_key,
    anonymize_split_path,
    build_patient_records,
)
from dicom_preprocess import CACHE_VERSION
from experiment_registry import get_experiment
from train_catdog import predict, seed_everything, train_one_epoch
from transforms_vet import make_transforms
from vet_dataset import VetDicomDataset
from vet_training import evaluate_loader

DECLARED_REPS: Tuple[int, ...] = (0, 1, 2)
BASE_SEED = 42
N_FOLDS = 5
INNER_VAL_FRACTION = 0.15
EXPECTED_ANIMALS = 185
EXPECTED_IMAGES = 587
EXPECTED_CORRECTIONS = 12
ALLOWED_CONFIGS = ("M0", "M1", "M2")
# Fixed from the original split's validation choice. Not re-chosen per fold.
FIXED_LR = {"M0": 3e-4, "M1": 3e-4, "M2": 1e-4}
# Archive folders confirmed against the adjudication sheet. Ownerless animals.
EXPECTED_EXCLUDED = ("Catei/Patient 38", "Catei/Patient 17")
EXPECTED_CORRECTED = (
    "Pisici/Patient 54",
    "Pisici/Patient 76",
    "Catei/Patient 60",
    "Catei/Patient 99",
    "Pisici/Patient 47",
    "Pisici/Patient 70",
    "Catei/Patient 32",
    "Pisici/Patient 42",
    "Catei/Patient 27",
    "Pisici/Patient 9",
    "Pisici/Patient 33",
    "Pisici/Patient 15",
)
LABELS = {"Dog": LABEL_DOG, "Cat": LABEL_CAT}
SCRIPT_DIR = Path(__file__).resolve().parent
FOLDS_DIR = SCRIPT_DIR / "cv_primary_splits"


def _tag_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " | ".join(str(v).strip() for v in value if str(v).strip())
    return str(value).strip()


def read_body_part(path: Path) -> str:
    """BodyPartExamined only. An empty tag stays empty; nothing is imputed."""
    ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    return _tag_str(getattr(ds, "BodyPartExamined", None))


def load_adjudication(path: Path) -> Dict[str, str]:
    if not path.is_file():
        raise SystemExit(f"Adjudication sheet not found: {path}")
    out: Dict[str, str] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            folder = str(Path(row["source_folder"]))
            # source_folder is absolute; the archive key is species/Patient N.
            parts = Path(folder).parts
            key = f"{parts[-2]}/{parts[-1]}"
            verdict = row["adjudicated_species"].strip()
            if not verdict:
                raise SystemExit(f"Adjudication incomplete for {key}.")
            if key in out:
                raise SystemExit(f"Duplicate adjudication row for {key}.")
            out[key] = verdict
    return out


def build_cohort(data_root: Path, anon_root: Path, adjudication_csv: Path) -> Dict[str, Any]:
    """185 animals, adjudicated target, folder label kept only as y_folder."""
    decisions = load_adjudication(adjudication_csv)
    records = build_patient_records(data_root)
    animals: Dict[str, Dict[str, Any]] = {}
    excluded: List[Dict[str, Any]] = []
    corrected: List[str] = []

    for rec in records:
        archive = rec.patient_key
        verdict = decisions.get(archive)
        if verdict == "Indeterminate":
            animal_id = anonymize_patient_key(archive)
            excluded.append(
                {
                    "archive_folder": archive,
                    "animal_id": animal_id,
                    "reason": "adjudicated indeterminate",
                    "n_images": len(rec.image_paths),
                }
            )
            continue
        y_folder = int(rec.label)
        if verdict is None:
            y_adjudicated = y_folder
        else:
            if verdict not in LABELS:
                raise SystemExit(f"Unknown adjudicated species {verdict!r} for {archive}.")
            y_adjudicated = int(LABELS[verdict])
        if y_adjudicated != y_folder:
            corrected.append(archive)
        animal_id = anonymize_patient_key(archive)
        images = []
        for src in rec.image_paths:
            rel = src.resolve().relative_to(data_root.resolve()).as_posix()
            image_id = anonymize_split_path(rel)
            anon_path = anon_root / image_id
            if not anon_path.is_file():
                raise SystemExit(f"Anonymized image missing: {image_id}")
            images.append(
                {
                    "image_id": image_id,
                    "y_adjudicated": y_adjudicated,
                    "y_folder": y_folder,
                    "region": read_body_part(anon_path),
                }
            )
        images.sort(key=lambda row: row["image_id"])
        if animal_id in animals:
            raise SystemExit(f"Duplicate anonymized animal id {animal_id}.")
        animals[animal_id] = {
            "animal_id": animal_id,
            "y_adjudicated": y_adjudicated,
            "y_folder": y_folder,
            "n_images": len(images),
            "images": images,
        }

    n_images = sum(a["n_images"] for a in animals.values())
    excluded_folders = tuple(sorted(e["archive_folder"] for e in excluded))
    if excluded_folders != tuple(sorted(EXPECTED_EXCLUDED)):
        raise SystemExit(
            "Excluded animals are not the two indeterminate folders. "
            f"Found {excluded_folders}."
        )
    if sorted(corrected) != sorted(EXPECTED_CORRECTED):
        raise SystemExit(
            "Folder corrections are not the declared 12. "
            f"Found {len(corrected)}: {sorted(corrected)}."
        )
    if len(animals) != EXPECTED_ANIMALS or n_images != EXPECTED_IMAGES:
        raise SystemExit(
            "Cohort count differs from the declared 185 animals and 587 images. "
            f"Real counts: {len(animals)} animals, {n_images} images, "
            f"{len(excluded)} excluded ({excluded_folders}). "
            "No fold file was written."
        )
    # Every image of an animal is stored on that animal, so a later animal split
    # cannot separate them. Reject duplicate image ids anyway.
    seen = set()
    for animal in animals.values():
        for image in animal["images"]:
            if image["image_id"] in seen:
                raise SystemExit(f"Duplicate image id {image['image_id']}.")
            seen.add(image["image_id"])
    return {"animals": animals, "excluded": excluded, "n_images": n_images}


def _weights_from_animals(
    animal_ids: Sequence[str],
    animals: Dict[str, Dict[str, Any]],
    label_key: str = "y_adjudicated",
) -> Dict[str, Any]:
    """w_c = N / (2 n_c) on internal-training animals, not on images."""
    if label_key not in ("y_adjudicated", "y_folder"):
        raise SystemExit(f"Unknown training label {label_key!r}.")
    n_c = [0, 0]
    for animal_id in animal_ids:
        n_c[int(animals[animal_id][label_key])] += 1
    total = float(sum(n_c))
    if min(n_c) < 1:
        raise SystemExit(f"Internal-training animals are missing a class: dog={n_c[0]} cat={n_c[1]}.")
    return {
        "unit": "animal",
        "N": int(total),
        "n_dog": n_c[0],
        "n_cat": n_c[1],
        "w_dog": total / (2.0 * n_c[0]),
        "w_cat": total / (2.0 * n_c[1]),
        "label_key": label_key,
    }


def animal_image_weight(n_images: int) -> float:
    """Each image of an animal with n images gets weight 1/n."""
    if n_images < 1:
        raise SystemExit(f"Animal image count {n_images} is not positive.")
    return 1.0 / float(n_images)


def image_weights_for_meta(
    meta: Sequence[Dict[str, Any]],
    animals: Dict[str, Dict[str, Any]],
) -> List[float]:
    return [animal_image_weight(int(animals[row["animal_id"]]["n_images"])) for row in meta]


def animal_weight_sums(meta: Sequence[Dict[str, Any]], weights: Sequence[float]) -> Dict[str, float]:
    sums: Dict[str, float] = {}
    for row, weight in zip(meta, weights):
        animal_id = str(row["animal_id"])
        sums[animal_id] = sums.get(animal_id, 0.0) + float(weight)
    return sums


def class_weighted_mean_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor,
    label_smoothing: float,
) -> torch.Tensor:
    """Same reduction as the current training criterion: CrossEntropyLoss with class weights."""
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)(logits, labels)


def animal_weighted_batch_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor,
    animal_weights: torch.Tensor,
    label_smoothing: float,
) -> torch.Tensor:
    """Sum of (class weight * animal image weight * per-image loss) / sum of those weights."""
    per_sample = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=label_smoothing, reduction="none"
    )(logits, labels)
    weights = class_weights[labels] * animal_weights
    return (per_sample * animal_weights).sum() / weights.sum()


def train_one_epoch_animal_weight(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    class_weights: torch.Tensor,
    label_smoothing: float,
    max_grad_norm: float = 0.0,
) -> Tuple[float, float]:
    """Training loop with animal image weights. Validation still uses the unweighted criterion."""
    model.train()
    total_loss = 0.0
    correct = 0
    n = 0
    for x, y, animal_w in loader:
        x = x.to(device)
        y = y.to(device)
        animal_w = animal_w.to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = animal_weighted_batch_loss(logits, y, class_weights, animal_w, label_smoothing)
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total_loss += float(loss.detach().cpu().item()) * y.size(0)
        pred = torch.argmax(logits, dim=1)
        correct += int((pred == y).sum().detach().cpu().item())
        n += int(y.size(0))
    return total_loss / max(1, n), correct / max(1, n)


def make_repetition(cohort: Dict[str, Any], rep: int) -> Dict[str, Any]:
    if rep not in DECLARED_REPS:
        raise SystemExit(f"Repetition {rep} is outside the declared set {DECLARED_REPS}.")
    seed = BASE_SEED + rep
    animals: Dict[str, Dict[str, Any]] = cohort["animals"]
    ids = sorted(animals)
    y = np.asarray([animals[i]["y_adjudicated"] for i in ids], dtype=int)
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    folds = []
    external = {}
    for fold, (tr_idx, te_idx) in enumerate(splitter.split(np.zeros(len(ids)), y)):
        held_out = [ids[i] for i in te_idx]
        train_ids = [ids[i] for i in tr_idx]
        # Same seed for every configuration: the draw is stored here, not redone per model.
        inner_train, inner_val = train_test_split(
            train_ids,
            test_size=INNER_VAL_FRACTION,
            stratify=[animals[i]["y_adjudicated"] for i in train_ids],
            random_state=seed,
        )
        held_set, train_set, val_set = set(held_out), set(inner_train), set(inner_val)
        if held_set & train_set or held_set & val_set or train_set & val_set:
            raise SystemExit(f"Fold {fold} sets overlap.")
        if held_set | train_set | val_set != set(ids):
            raise SystemExit(f"Fold {fold} does not cover the cohort.")
        for animal_id in held_out:
            external[animal_id] = fold
        folds.append(
            {
                "fold": fold,
                "held_out": sorted(held_out),
                "internal_train": sorted(inner_train),
                "internal_val": sorted(inner_val),
                "n_animals": {
                    "held_out": len(held_out),
                    "internal_train": len(inner_train),
                    "internal_val": len(inner_val),
                },
                "n_images": {
                    "held_out": sum(animals[i]["n_images"] for i in held_out),
                    "internal_train": sum(animals[i]["n_images"] for i in inner_train),
                    "internal_val": sum(animals[i]["n_images"] for i in inner_val),
                },
                "class_counts_animals": {
                    "held_out_dog": sum(animals[i]["y_adjudicated"] == LABEL_DOG for i in held_out),
                    "held_out_cat": sum(animals[i]["y_adjudicated"] == LABEL_CAT for i in held_out),
                    "internal_train_dog": sum(animals[i]["y_adjudicated"] == LABEL_DOG for i in inner_train),
                    "internal_train_cat": sum(animals[i]["y_adjudicated"] == LABEL_CAT for i in inner_train),
                    "internal_val_dog": sum(animals[i]["y_adjudicated"] == LABEL_DOG for i in inner_val),
                    "internal_val_cat": sum(animals[i]["y_adjudicated"] == LABEL_CAT for i in inner_val),
                },
                "class_weights_internal_train": _weights_from_animals(inner_train, animals),
            }
        )
    if set(external) != set(ids) or any(
        sum(animal_id in fold["held_out"] for fold in folds) != 1 for animal_id in ids
    ):
        raise SystemExit("An animal is missing from the external folds or appears in more than one.")
    animal_rows = {}
    for animal_id in ids:
        row = dict(animals[animal_id])
        row["external_fold"] = external[animal_id]
        animal_rows[animal_id] = row
    n_dog = sum(a["y_adjudicated"] == LABEL_DOG for a in animal_rows.values())
    n_cat = sum(a["y_adjudicated"] == LABEL_CAT for a in animal_rows.values())
    return {
        "schema": "cv_primary_folds_v1",
        "repetition": rep,
        "n_repetitions_declared": len(DECLARED_REPS),
        "declared_reps": list(DECLARED_REPS),
        "split_seed": seed,
        "internal_val_seed": seed,
        "training_seed": seed,
        "internal_val_fraction": INNER_VAL_FRACTION,
        "n_folds": N_FOLDS,
        "n_animals": len(animal_rows),
        "n_images": cohort["n_images"],
        "n_dog_adjudicated": n_dog,
        "n_cat_adjudicated": n_cat,
        "n_folder_corrections": EXPECTED_CORRECTIONS,
        "label_rule": (
            "Training target is y_adjudicated. y_folder is the archive folder and is "
            "reference only; it is not the loss target."
        ),
        "class_weight_rule": (
            "Inside each fold, w_c = N / (2 * n_c) on internal-training animals only. "
            "N and n_c count animals. Internal-validation animals are excluded."
        ),
        "same_folds_for_every_configuration": True,
        "excluded": cohort["excluded"],
        "fixed_learning_rates": FIXED_LR,
        "animals": animal_rows,
        "folds": folds,
    }


def write_folds(args: argparse.Namespace) -> None:
    cohort = build_cohort(Path(args.data_root), Path(args.anon_root), Path(args.adjudication_csv))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for rep in args.reps:
        payload = make_repetition(cohort, rep)
        dest = out_dir / f"folds_rep{rep}.json"
        dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"wrote {dest} animals={payload['n_animals']} images={payload['n_images']} "
            f"dog={payload['n_dog_adjudicated']} cat={payload['n_cat_adjudicated']} "
            f"seed={payload['split_seed']}"
        )
        for fold in payload["folds"]:
            counts = fold["n_animals"]
            images = fold["n_images"]
            classes = fold["class_counts_animals"]
            print(
                f"  rep {rep} fold {fold['fold']}: "
                f"held-out {counts['held_out']} animals / {images['held_out']} images "
                f"(dog {classes['held_out_dog']}, cat {classes['held_out_cat']}); "
                f"internal train {counts['internal_train']} / val {counts['internal_val']} animals "
                f"({images['internal_train']} / {images['internal_val']} images)"
            )


def load_folds(path: Path, rep: int) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload["repetition"]) != rep:
        raise SystemExit(f"{path} is repetition {payload['repetition']}, not {rep}.")
    if tuple(payload["declared_reps"]) != DECLARED_REPS:
        raise SystemExit("Fold file repetition declaration does not match the script.")
    if int(payload["n_animals"]) != EXPECTED_ANIMALS or int(payload["n_images"]) != EXPECTED_IMAGES:
        raise SystemExit(
            f"Fold file counts are {payload['n_animals']} animals and {payload['n_images']} images."
        )
    return payload


def _check_regions(data_root: Path, images: Sequence[Dict[str, Any]]) -> None:
    for image in images:
        path = data_root / image["image_id"]
        if not path.is_file():
            raise SystemExit(f"Missing image for training: {image['image_id']}")
        live = read_body_part(path)
        if live != image["region"]:
            raise SystemExit(
                f"BodyPartExamined for {image['image_id']} is {live!r}, "
                f"fold file has {image['region']!r}. No region was substituted."
            )


class CvImageDataset(VetDicomDataset):
    """Same DICOM cache as the study, keyed by the anonymized image id."""

    def __init__(self, samples: List[Tuple[Path, int]], image_ids: Sequence[str], cache_dir: Path, transform: Any) -> None:
        super().__init__(samples, cache_dir, transform, offline_preprocess="default")
        self._id_by_path = {path.resolve(): image_id for (path, _), image_id in zip(samples, image_ids)}

    def _cache_path(self, dcm_path: Path) -> Path:
        image_id = self._id_by_path[dcm_path.resolve()]
        key = f"{CACHE_VERSION}:default:{image_id}"
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()  # nosec - cache filename
        return self.cache_dir / f"{digest}.npy"


class CvWeightedImageDataset(CvImageDataset):
    """Training-only dataset that also returns the animal image weight."""

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        image_ids: Sequence[str],
        cache_dir: Path,
        transform: Any,
        sample_weights: Sequence[float],
    ) -> None:
        super().__init__(samples, image_ids, cache_dir, transform)
        if len(sample_weights) != len(samples):
            raise SystemExit("Sample weights do not match the training images.")
        self._sample_weights = [float(w) for w in sample_weights]

    def __getitem__(self, idx: int):
        image, label = super().__getitem__(idx)
        return image, label, self._sample_weights[idx]


def _loader(samples, image_ids, cache_dir, transform, batch_size, num_workers, shuffle, seed, sample_weights=None) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    if sample_weights is None:
        dataset: Any = CvImageDataset(samples, image_ids, cache_dir, transform)
    else:
        dataset = CvWeightedImageDataset(samples, image_ids, cache_dir, transform, sample_weights)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
    )


def _expand(
    animal_ids: Sequence[str],
    animals: Dict[str, Any],
    data_root: Path,
    which: str,
    label_key: str,
):
    samples: List[Tuple[Path, int]] = []
    image_ids: List[str] = []
    meta: List[Dict[str, Any]] = []
    for animal_id in animal_ids:
        animal = animals[animal_id]
        for image in animal["images"]:
            # Loss and internal validation use label_key. Both labels stay in meta.
            samples.append((data_root / image["image_id"], int(image[label_key])))
            image_ids.append(image["image_id"])
            meta.append(
                {
                    "image_id": image["image_id"],
                    "animal_id": animal_id,
                    "y_adjudicated": int(image["y_adjudicated"]),
                    "y_folder": int(image["y_folder"]),
                    "region": image["region"],
                    "split": which,
                }
            )
    return samples, image_ids, meta


def train_one_fold(
    args: argparse.Namespace,
    payload: Dict[str, Any],
    fold: Dict[str, Any],
    config: str,
    device: torch.device,
) -> None:
    fold_dir = Path(args.out_dir) / f"rep{args.rep}" / config / f"fold_{fold['fold']}"
    done = fold_dir / "run.json"
    pred_path = fold_dir / "predictions.csv"
    if done.exists() and pred_path.exists() and not args.overwrite:
        previous = json.loads(done.read_text(encoding="utf-8"))
        previous_label = previous.get("train_label", "y_adjudicated")
        if previous_label != args.train_label:
            raise SystemExit(
                f"{done} was trained on {previous_label}, not {args.train_label}. "
                "Refusing to skip or overwrite it. Use a new output folder."
            )
        previous_weight = previous.get("image_weight", "none")
        if previous_weight != args.image_weight:
            raise SystemExit(
                f"{done} used image_weight {previous_weight}, not {args.image_weight}. "
                "Refusing to skip or overwrite it. Use a new output folder."
            )
        print(f"{config} rep {args.rep} fold {fold['fold']}: already done, skipping", flush=True)
        return
    fold_dir.mkdir(parents=True, exist_ok=True)

    animals = payload["animals"]
    data_root = Path(args.data_root)
    held_images = [image for animal_id in fold["held_out"] for image in animals[animal_id]["images"]]
    _check_regions(data_root, held_images)

    seed = int(payload["training_seed"])
    seed_everything(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    exp = get_experiment(config)
    if exp["code"] not in ALLOWED_CONFIGS:
        raise SystemExit(f"Refusing to train {config}.")
    lr = float(FIXED_LR[config])
    train_t, eval_t = make_transforms(
        args.img_size,
        augmentation=exp["augmentation"],
        resize_mode=exp["resize_mode"],
        train_geom=str(exp.get("train_geom", "default")),
    )
    cache = Path(args.cache_dir)
    label_key = args.train_label
    train_s, train_ids, train_meta = _expand(fold["internal_train"], animals, data_root, "internal_train", label_key)
    val_s, val_ids, _ = _expand(fold["internal_val"], animals, data_root, "internal_val", label_key)
    held_s, held_ids, held_meta = _expand(fold["held_out"], animals, data_root, "held_out", label_key)
    if any(y != meta[label_key] for (_, y), meta in zip(held_s, held_meta)):
        raise SystemExit(f"Held-out sample label is not {label_key}.")
    train_weights = None
    if args.image_weight == "animal":
        train_weights = image_weights_for_meta(train_meta, animals)
        sums = animal_weight_sums(train_meta, train_weights)
        if any(abs(total - 1.0) > 1e-12 for total in sums.values()):
            raise SystemExit("Animal image weights do not sum to 1 for every training animal.")
    train_loader = _loader(
        train_s, train_ids, cache, train_t, args.batch_size, args.num_workers, True, seed, train_weights
    )
    val_loader = _loader(val_s, val_ids, cache, eval_t, args.batch_size, args.num_workers, False, seed)

    # Frozen fold weights are the adjudicated ones. Recompute from the training label
    # on the same internal-training animals. The adjudicated default matches the file.
    weights_info = _weights_from_animals(fold["internal_train"], animals, label_key)
    if label_key == "y_adjudicated":
        frozen = fold["class_weights_internal_train"]
        if (
            int(frozen["n_dog"]) != weights_info["n_dog"]
            or int(frozen["n_cat"]) != weights_info["n_cat"]
            or abs(float(frozen["w_dog"]) - weights_info["w_dog"]) > 1e-12
            or abs(float(frozen["w_cat"]) - weights_info["w_cat"]) > 1e-12
        ):
            raise SystemExit("Recomputed adjudicated class weights do not match the fold file.")
    class_weights = torch.tensor(
        [weights_info["w_dog"], weights_info["w_cat"]], dtype=torch.float32, device=device
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    model = build_architecture(
        exp["architecture"], num_classes=2, fc_dropout=0.0, pretrained=bool(exp["pretrained"])
    ).to(device)
    finetune_scope = str(exp.get("finetune_scope", "last_block"))
    set_training_phase(model, exp["architecture"], "head", finetune_scope=finetune_scope)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=args.weight_decay
    )

    best_f1, best_epoch, best_state, stale = -1.0, 0, None, 0
    phase = "head"
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for epoch in range(1, args.max_epochs + 1):
        if epoch == args.epochs_head + 1:
            # Patience is not reset at this boundary.
            phase = "finetune"
            set_training_phase(model, exp["architecture"], "finetune", finetune_scope=finetune_scope)
            optimizer = AdamW(
                filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=args.weight_decay
            )
        # train_one_epoch calls model.train(), including frozen batch-norm layers.
        # Animal image weights apply only here. Validation uses criterion unchanged.
        if args.image_weight == "animal":
            tr_loss, tr_acc = train_one_epoch_animal_weight(
                model,
                train_loader,
                device,
                optimizer,
                class_weights,
                args.label_smoothing,
                max_grad_norm=args.max_grad_norm if phase == "finetune" else 0.0,
            )
        else:
            tr_loss, tr_acc = train_one_epoch(
                model,
                train_loader,
                device,
                optimizer,
                criterion,
                max_grad_norm=args.max_grad_norm if phase == "finetune" else 0.0,
            )
        va_loss, va_acc, va_f1 = evaluate_loader(model, val_loader, device, criterion)
        history.append(
            {
                "epoch": epoch,
                "phase": phase,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
                "val_macro_f1": va_f1,
            }
        )
        print(
            f"  {config} rep {args.rep} fold {fold['fold']} [{phase}] epoch {epoch}: "
            f"train_acc={tr_acc:.3f} val_acc={va_acc:.3f} val_macro_f1={va_f1:.3f}",
            flush=True,
        )
        if va_f1 > best_f1:
            best_f1, best_epoch, stale = va_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.early_stop_patience:
                break
    training_seconds = time.perf_counter() - t0
    if best_state is None:
        raise SystemExit("Training produced no checkpoint.")
    model.load_state_dict(best_state)

    held_loader = _loader(held_s, held_ids, cache, eval_t, args.batch_size, args.num_workers, False, seed)
    y_true, _y_pred, y_prob = predict(model, held_loader, device, tta=True)
    if len(y_prob) != len(held_meta) or not np.array_equal(y_true, [m[label_key] for m in held_meta]):
        raise SystemExit("Prediction order does not match the held-out images.")

    with pred_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "image_id",
                "animal_id",
                "rep",
                "fold",
                "config",
                "y_adjudicated",
                "y_folder",
                "p_cat",
                "region",
            ],
        )
        writer.writeheader()
        for meta, prob in zip(held_meta, y_prob.tolist()):
            writer.writerow(
                {
                    "image_id": meta["image_id"],
                    "animal_id": meta["animal_id"],
                    "rep": args.rep,
                    "fold": fold["fold"],
                    "config": config,
                    "y_adjudicated": meta["y_adjudicated"],
                    "y_folder": meta["y_folder"],
                    "p_cat": f"{float(prob):.8f}",
                    "region": meta["region"],
                }
            )
    run = {
        "rep": args.rep,
        "fold": fold["fold"],
        "config": config,
        "architecture": exp["architecture"],
        "lr": lr,
        "selected_epoch": best_epoch,
        "val_macro_f1": best_f1,
        "training_time_seconds": round(training_seconds, 3),
        "seed": seed,
        "epochs_ran": history[-1]["epoch"],
        "train_label": label_key,
        "image_weight": args.image_weight,
        "class_weights": weights_info,
        "history": history,
        "inference": "mean of image and horizontal-flip softmax; animal score is mean p_cat; threshold 0.5",
    }
    done.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    torch.save(
        {"model_state_dict": best_state, "architecture": exp["architecture"], "lr": lr, "img_size": args.img_size},
        fold_dir / "best_model.pt",
    )
    print(
        f"{config} rep {args.rep} fold {fold['fold']}: lr={lr:g} epoch={best_epoch} "
        f"val_macro_f1={best_f1:.4f} train_min={training_seconds / 60:.1f}",
        flush=True,
    )


def _write_versions(path: Path, device: torch.device) -> None:
    lines = [
        f"python {platform.python_version()}",
        f"torch {torch.__version__}",
        f"cuda_available {torch.cuda.is_available()}",
        f"device {device}",
    ]
    if torch.cuda.is_available():
        lines.append(f"cuda_device {torch.cuda.get_device_name(0)}")
    for dist in (
        "torchvision",
        "numpy",
        "scikit-learn",
        "scipy",
        "pydicom",
        "pillow",
        "opencv-python",
        "opencv-python-headless",
    ):
        try:
            lines.append(f"{dist} {importlib_metadata.version(dist)}")
        except importlib_metadata.PackageNotFoundError:
            lines.append(f"{dist} NOT_INSTALLED")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _assemble(rep_dir: Path, config: str) -> None:
    rows: List[Dict[str, str]] = []
    runs: List[Dict[str, Any]] = []
    for fold in range(N_FOLDS):
        fold_dir = rep_dir / config / f"fold_{fold}"
        pred = fold_dir / "predictions.csv"
        run_path = fold_dir / "run.json"
        if not pred.exists() or not run_path.exists():
            print(f"{config}: fold {fold} incomplete; combined files not written", flush=True)
            return
        with pred.open(encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
        run = json.loads(run_path.read_text(encoding="utf-8"))
        runs.append({k: run[k] for k in ("rep", "fold", "config", "lr", "selected_epoch", "val_macro_f1", "training_time_seconds", "seed")})
    rows.sort(key=lambda r: (int(r["fold"]), r["animal_id"], r["image_id"]))
    fieldnames = ["image_id", "animal_id", "rep", "fold", "config", "y_adjudicated", "y_folder", "p_cat", "region"]
    out_csv = rep_dir / config / "predictions_images.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    runs_path = rep_dir / config / "runs.csv"
    with runs_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["rep", "fold", "config", "lr", "selected_epoch", "val_macro_f1", "training_time_seconds", "seed"],
        )
        writer.writeheader()
        writer.writerows(runs)
    print(f"assembled {out_csv} ({len(rows)} images) and {runs_path}", flush=True)


def _refuse_adjudicated_output(out: Path) -> None:
    """Folder-label training must land in a new folder, including on Drive."""
    if "cv_primary" in out.parts:
        raise SystemExit(
            f"Folder-label training must not write into {out}. "
            "Use a new folder, for example cv_primary_folder."
        )
    if not out.exists():
        return
    for run_path in sorted(out.glob("rep*/**/run.json")):
        previous = json.loads(run_path.read_text(encoding="utf-8"))
        previous_label = previous.get("train_label", "y_adjudicated")
        if previous_label != "y_folder":
            raise SystemExit(
                f"{run_path} was trained on {previous_label}. "
                "Refusing to reuse that folder. Use a new output folder."
            )
    for pred_path in sorted(out.glob("rep*/*/predictions_images.csv")):
        marker = pred_path.parent / "fold_0" / "run.json"
        if not marker.is_file():
            raise SystemExit(
                f"{pred_path} is an existing assembled run without a folder-label record. "
                "Refusing to reuse that folder. Use a new output folder."
            )
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous.get("train_label") != "y_folder":
            raise SystemExit(
                f"{pred_path} is not a folder-label run. "
                "Refusing to reuse that folder. Use a new output folder."
            )


def _refuse_animal_weight_output(out: Path) -> None:
    """Animal-weighted training must land in a new folder."""
    if "cv_primary" in out.parts or "cv_primary_folder" in out.parts:
        raise SystemExit(
            f"Animal-weighted training must not write into {out}. "
            "Use a new folder, for example cv_primary_animal_weight."
        )
    if not out.exists():
        return
    for run_path in sorted(out.glob("rep*/**/run.json")):
        previous = json.loads(run_path.read_text(encoding="utf-8"))
        previous_weight = previous.get("image_weight", "none")
        if previous_weight != "animal":
            raise SystemExit(
                f"{run_path} used image_weight {previous_weight}. "
                "Refusing to reuse that folder. Use a new output folder."
            )
        previous_label = previous.get("train_label", "y_adjudicated")
        if previous_label != "y_adjudicated":
            raise SystemExit(
                f"{run_path} was trained on {previous_label}. "
                "Refusing to reuse that folder. Use a new output folder."
            )
    for pred_path in sorted(out.glob("rep*/*/predictions_images.csv")):
        marker = pred_path.parent / "fold_0" / "run.json"
        if not marker.is_file():
            raise SystemExit(
                f"{pred_path} is an existing assembled run without an animal-weight record. "
                "Refusing to reuse that folder. Use a new output folder."
            )
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous.get("image_weight") != "animal":
            raise SystemExit(
                f"{pred_path} is not an animal-weight run. "
                "Refusing to reuse that folder. Use a new output folder."
            )


def train_command(args: argparse.Namespace) -> None:
    if args.rep not in DECLARED_REPS:
        raise SystemExit(
            f"Repetition {args.rep} is not in the declared set {list(DECLARED_REPS)}. "
            "The count is fixed and is not changed from this command."
        )
    for config in args.configs:
        if config not in ALLOWED_CONFIGS:
            raise SystemExit(f"Refusing {config}. This entry point trains only M0, M1, and M2.")
    if args.train_label not in ("y_adjudicated", "y_folder"):
        raise SystemExit(f"Unknown training label {args.train_label!r}.")
    if args.image_weight not in ("none", "animal"):
        raise SystemExit(f"Unknown image weight {args.image_weight!r}.")
    if args.image_weight == "animal" and args.train_label != "y_adjudicated":
        raise SystemExit("Animal image weights are defined for the adjudicated training label only.")
    if args.out_dir is None:
        if args.image_weight == "animal":
            folder = "cv_primary_animal_weight"
        else:
            folder = "cv_primary" if args.train_label == "y_adjudicated" else "cv_primary_folder"
        args.out_dir = SCRIPT_DIR / "outputs" / folder
    out = Path(args.out_dir).resolve()
    if "test_comparison" in out.parts:
        raise SystemExit("Refusing to write inside test_comparison.")
    if args.train_label == "y_folder":
        _refuse_adjudicated_output(out)
    if args.image_weight == "animal":
        _refuse_animal_weight_output(out)
    folds_path = Path(args.folds_dir) / f"folds_rep{args.rep}.json"
    payload = load_folds(folds_path, args.rep)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Declared repetitions: {list(DECLARED_REPS)} "
        f"(split seed and training seed = {BASE_SEED}+rep). "
        f"This process runs repetition {args.rep} only, configs {' then '.join(args.configs)}. "
        f"Device: {device}. GPU bitwise determinism was not verified.",
        flush=True,
    )
    print(
        f"Training label: {args.train_label}. "
        f"Image weight: {args.image_weight}. "
        "Folds stay the assignment stored in the fold file. "
        "Class weights and internal-validation macro-F1 use the training label.",
        flush=True,
    )
    print(
        "Learning rates fixed from the original split's validation choice, "
        "not from the test set and not re-chosen per fold: "
        + ", ".join(f"{k} {FIXED_LR[k]:g}" for k in args.configs),
        flush=True,
    )
    if args.dry_run:
        for config in args.configs:
            print(
                f"dry-run {config}: lr={FIXED_LR[config]:g} folds={N_FOLDS} "
                f"out={out / f'rep{args.rep}' / config}",
                flush=True,
            )
        return
    torch.set_num_threads(args.threads)
    rep_dir = out / f"rep{args.rep}"
    _write_versions(rep_dir / "package_versions.txt", device)
    for config in args.configs:
        _write_versions(rep_dir / config / "package_versions.txt", device)
        for fold in payload["folds"]:
            train_one_fold(args, payload, fold, config, device)
        _assemble(rep_dir, config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    write = sub.add_parser("write-folds", help="Write folds_rep{r}.json and exit.")
    write.add_argument("--reps", type=int, nargs="+", default=list(DECLARED_REPS))
    # The case sheet is local and is not part of this repository.
    write.add_argument("--data_root", type=Path, default=Path("vet_dataset"))
    write.add_argument("--anon_root", type=Path, default=Path("vet_dataset_anon"))
    write.add_argument(
        "--adjudication_csv",
        type=Path,
        default=Path("private/adjudication_sheet.csv"),
    )
    write.add_argument("--out_dir", type=Path, default=FOLDS_DIR)
    write.set_defaults(func=write_folds)

    train = sub.add_parser("train", help="Train the given configs for one declared repetition.")
    train.add_argument("--rep", type=int, required=True)
    train.add_argument("--configs", nargs="+", default=["M0", "M2", "M1"])
    train.add_argument("--data_root", type=Path, default=Path("vet_dataset_anon"))
    train.add_argument("--folds_dir", type=Path, default=FOLDS_DIR)
    train.add_argument(
        "--train_label",
        choices=("y_adjudicated", "y_folder"),
        default="y_adjudicated",
        help="Loss, class weights, and internal-validation label. Folds are not redrawn.",
    )
    train.add_argument(
        "--image_weight",
        choices=("none", "animal"),
        default="none",
        help=(
            "none keeps the current per-image loss. animal weights each training image by "
            "1 / n_images of its animal, times the class weight. Validation is unchanged."
        ),
    )
    train.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help=(
            "Default: outputs/cv_primary for y_adjudicated, outputs/cv_primary_folder for y_folder, "
            "outputs/cv_primary_animal_weight for --image_weight animal. "
            "Folder-label and animal-weight training refuse the adjudicated cv_primary folder, including a copy on Drive."
        ),
    )
    train.add_argument("--cache_dir", type=Path, default=Path("/content/cv_dicom_cache") if Path("/content").is_dir() else SCRIPT_DIR / "cache_dicom_uint8_cv_primary")
    train.add_argument("--img_size", type=int, default=224)
    train.add_argument("--batch_size", type=int, default=16)
    train.add_argument("--max_epochs", type=int, default=50)
    train.add_argument("--epochs_head", type=int, default=5)
    train.add_argument("--early_stop_patience", type=int, default=10)
    train.add_argument("--weight_decay", type=float, default=5e-4)
    train.add_argument("--label_smoothing", type=float, default=0.05)
    train.add_argument("--max_grad_norm", type=float, default=1.0)
    train.add_argument("--num_workers", type=int, default=0)
    train.add_argument("--threads", type=int, default=8)
    train.add_argument("--overwrite", action="store_true")
    train.add_argument("--dry_run", action="store_true", help="Load the folds and print the run, then exit.")
    train.set_defaults(func=train_command)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
