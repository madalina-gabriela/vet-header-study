#!/usr/bin/env python3
"""Checks for --image_weight animal. Does not train and does not read DICOM files."""
from __future__ import annotations

import json
import unittest

import torch
import torch.nn as nn

from cv_primary import (
    FOLDS_DIR,
    animal_weight_sums,
    animal_weighted_batch_loss,
    build_parser,
    class_weighted_mean_loss,
    image_weights_for_meta,
    load_folds,
)

A10 = "Pisici/pt_fbfe5e92c1b110ea"
LABEL_SMOOTHING = 0.05


class ImageWeightTests(unittest.TestCase):
    def test_default_parser_keeps_adjudicated_path(self) -> None:
        args = build_parser().parse_args(["train", "--rep", "0"])
        self.assertEqual(args.image_weight, "none")
        self.assertEqual(args.train_label, "y_adjudicated")
        self.assertIsNone(args.out_dir)

    def test_without_option_loss_matches_current_criterion(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(8, 2)
        labels = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1])
        class_weights = torch.tensor([0.88028169, 1.15740741], dtype=torch.float32)
        previous = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
        current = class_weighted_mean_loss(logits, labels, class_weights, LABEL_SMOOTHING)
        self.assertTrue(torch.equal(previous(logits, labels), current))

    def test_animal_weights_of_one_match_old_cross_entropy(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(32, 2)
        labels = torch.tensor([0, 1] * 16)
        class_weights = torch.tensor([0.88028169, 1.15740741], dtype=torch.float32)
        previous = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
        recovered = animal_weighted_batch_loss(
            logits,
            labels,
            class_weights,
            torch.ones(len(labels)),
            LABEL_SMOOTHING,
        )
        self.assertTrue(torch.equal(previous(logits, labels), recovered))

    def test_animal_weights_sum_equal_for_every_animal(self) -> None:
        payload = load_folds(FOLDS_DIR / "folds_rep0.json", 0)
        animals = payload["animals"]
        self.assertEqual(int(animals[A10]["y_adjudicated"]), 1)
        fold = payload["folds"][0]
        meta = []
        for animal_id in fold["internal_train"]:
            for image in animals[animal_id]["images"]:
                meta.append({"animal_id": animal_id, "image_id": image["image_id"]})
        weights = image_weights_for_meta(meta, animals)
        sums = animal_weight_sums(meta, weights)
        self.assertEqual(set(sums), set(fold["internal_train"]))
        reference = next(iter(sums.values()))
        for animal_id, total in sums.items():
            self.assertAlmostEqual(total, 1.0, places=12)
            self.assertAlmostEqual(total, reference, places=12)
            n_images = int(animals[animal_id]["n_images"])
            self.assertEqual(sum(1 for row in meta if row["animal_id"] == animal_id), n_images)

        class_info = fold["class_weights_internal_train"]
        class_weights = {0: float(class_info["w_dog"]), 1: float(class_info["w_cat"])}
        combined = {}
        for row, weight in zip(meta, weights):
            animal_id = row["animal_id"]
            y = int(animals[animal_id]["y_adjudicated"])
            combined[animal_id] = combined.get(animal_id, 0.0) + weight * class_weights[y]
        for animal_id, total in combined.items():
            y = int(animals[animal_id]["y_adjudicated"])
            self.assertAlmostEqual(total, class_weights[y], places=12)

    def test_animal_weight_parser_and_fold_label(self) -> None:
        args = build_parser().parse_args(["train", "--rep", "0", "--image_weight", "animal"])
        self.assertEqual(args.image_weight, "animal")
        self.assertEqual(args.train_label, "y_adjudicated")
        payload = json.loads((FOLDS_DIR / "folds_rep0.json").read_text(encoding="utf-8"))
        self.assertEqual(int(payload["animals"][A10]["y_adjudicated"]), 1)


if __name__ == "__main__":
    unittest.main()
