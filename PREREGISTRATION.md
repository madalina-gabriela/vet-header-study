# Analysis pre-specification

**Fixed on:** 2026-11-24, before any cross-validated training or header-baseline fitting.
The git commit that adds this file is the timestamp of record. Any later change is appended
under *Deviations* with its date and reason; nothing above that section is edited.

## Disclosure

The candidate models come from an earlier comparison of eleven configurations (M0–M10) on a
fixed 29-patient test split. That comparison is not used to justify the choice below: on the
test split, M0 and M2 had near-identical ROC-AUC (83.5 vs 83.6) and identical patient-level
predictions, so the ranking carries no information about which ordering of confidence is better.
The same patients reappear in the cross-validation below.

## Models

- **Primary:** M2 (EfficientNet-B0). **Secondary:** M0 (ResNet-18). Both are retrained from
  scratch in every fold on identical folds; existing checkpoints are not used.
- Both models are reported with equal prominence. A conclusion is stated in the main text only
  if it holds for both models; otherwise it is reported as model-dependent.
- Tests 3–6 use the primary model in the main text and the secondary model in the supplement.

## Labels

- Species ground truth for training was taken from curated archive folders.
- The DICOM header carries species in the non-standard field `OtherPatientIDs`
  (standard fields Patient Species Description / Code Sequence are empty in all 592 instances).
  Header and folder disagree for 18 of 187 patients.
- **Before cross-validation**, a veterinarian adjudicates those 18 patients from the images and
  clinical record, blinded to all model outputs. Possible outcomes: folder correct, header
  correct, or indeterminate.
- **Primary analysis:** adjudicated labels; indeterminate patients excluded and counted.
  **Sensitivity analysis:** original folder labels for all 187 patients.

## Test 2 — patient-level cross-validation

- `StratifiedGroupKFold`, 5 folds, stratified by species, grouped by patient, `random_state=42`.
- Inside each training fold: 15% of patients (stratified) held out as inner validation.
- Learning rate chosen from {1e-4, 3e-4} by inner-validation macro-F1; checkpoint selected by
  inner-validation macro-F1; all other settings as in protocol `compare_v1`.
- Out-of-fold predictions without test-time augmentation.
- Patient prediction: mean image-level P(cat); decision threshold 0.5.
- Intervals: 5000 bootstrap resamples over patients.

## Test 3 — header-only baselines versus pixels

L2-regularized logistic regression, fitted inside each training fold (regularization strength
chosen on inner validation), patient-level aggregation by mean probability.

- **H1, acquisition:** kVp, log(ExposureInuAs), ProtocolName (one-hot), PatientPosition.
  Pixel spacing and matrix size are constant in this cohort and are reported, not modelled.
- **H2:** H1 + log(PatientWeight) + PatientSex, each with a missing-value indicator.
- **H3:** H2 + named-breed indicator mapped to the species the breed belongs to.
- **Pixels:** primary-model OOF probability.
- **Combined:** H3 features + logit(pixel probability), fitted inside the fold.
- Excluded from all baselines: `OtherPatientIDs` (the header species field under audit) and
  StudyDescription / SeriesDescription / BodyPartExamined (anatomy; analysed separately).
- Metrics: patient-level ROC-AUC and balanced accuracy with patient-bootstrap intervals.

## Test 4 — risk–coverage

- Confidence: max(p, 1 − p) of the temperature-scaled patient probability.
- Report the full risk–coverage curve and AURC.
- Coverage at target risk 5%: threshold chosen on inner validation in each fold, applied to the
  held-out fold.
- "Risk ≤ 5%" is claimed only if the one-sided 95% Clopper–Pearson upper bound on the error
  rate among accepted patients is ≤ 0.05. Otherwise the result is reported as not demonstrable.

## Test 5 — calibration

- Temperature fitted on inner validation in each fold.
- ECE with 10 equal-width bins, Brier score, reliability diagram; before and after scaling.

## Test 6 — degradations

Applied to each fold's held-out images and scored with that fold's model:
JPEG quality {90, 70, 50, 30, 10}; additive Gaussian noise σ ∈ {0.01, 0.02, 0.05, 0.1}
(on [0, 1] intensities); downscale factor {2, 4, 8} then upsampled; bottom rows removed
{5, 10, 20}%; bit depth {8, 6, 4}; MONOCHROME1/2 inversion; VOI fallback to min–max scaling.

## Deviations

- **2026-11-24 (before any model fitting).** PatientPosition is `HFS` in all 592 instances
  (header audit, Test 1), so it cannot enter H1 and is reported as constant, like pixel spacing.
  H1 is kVp, log(ExposureInuAs), and ProtocolName.
