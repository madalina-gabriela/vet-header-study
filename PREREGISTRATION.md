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

## Amendment 1 — 2026-11-25 (before Tests 3, 4, 5 and 6)

**State at the time of writing.** Adjudication was completed on 2026-11-24 (ADJUDICATION_LOG.md).
The four cross-validation runs of Test 2 (M2 and M0, adjudicated and folder labels) have finished,
and the following were inspected: patient-level accuracy, ROC-AUC and error counts of each run,
and the training-label × scoring-label matrix (`label_matrix.py`, 185 patients). No header
baseline, temperature scaling, risk–coverage, calibration or degradation analysis has been run.

**Adjudication.** Performed by one veterinarian who had not seen any model output, using the
original DICOM images and the clinical record; the reviewer saw both the folder and the header
species. Result for the 18 discordant patients: header correct 12, folder correct 4, indeterminate 2.

**Labels for Tests 3–6.**
- **Primary:** adjudicated labels, 185 patients (2 indeterminate excluded), with the out-of-fold
  predictions of the runs trained on adjudicated labels.
- **Secondary:** folder labels, 187 patients, with the runs trained on folder labels.
- Folds differ between the two label regimes because stratification uses the label; each regime
  is analysed with its own folds. Comparisons across regimes are restricted to the 185 patients.

**Blind label audit (residual label noise).** Purpose: estimate how many labelling errors remain
among patients that neither the header nor the models flag.
- Pool: patients of the 185 whose header species matches the folder for every image and whose
  patient-level out-of-fold prediction agrees with the folder label for both M2 and M0
  (adjudicated-label runs).
- Sample: 36 patients, 18 per folder species, drawn with `numpy.random.default_rng(20261125)`;
  cases renamed B01–B36 in random order.
- Material: DICOM copies from the de-identified cohort with species-bearing and free-text fields
  removed (`OtherPatientIDs`, `PatientBirthName`, Patient Species Description / Code Sequence,
  `PatientWeight`, `PatientSex`, `StudyDescription`, `SeriesDescription`, `ProtocolName`,
  `BodyPartExamined`). Images only, without the clinical record. The reviewer does not see the
  folder label, the header, or any model output.
- Outcome per case: Dog, Cat or Indeterminate. Endpoint: proportion of audited patients whose
  reviewer species differs from the folder label, with an exact (Clopper–Pearson) 95% interval;
  if none differ, the one-sided 95% upper bound is reported.
- Disagreements are then re-adjudicated with the clinical record. Labels used in Tests 3–6 stay
  as fixed above; patients confirmed as mislabelled are reported and handled in a sensitivity
  analysis that re-scores the existing out-of-fold predictions with the corrected labels.

## Amendment 2 — 2026-11-25 (clarifications before any audit result)

The audit package had not been sent to the reviewer when this was written.

- **Header species signal.** The only species information in the headers is the non-standard
  field `OtherPatientIDs` (values: Cat 214, Dog 375, Rodent 3 images); the standard species
  fields are empty in all 592 instances. A patient is *header-concordant* if this field equals
  the folder species on every image, and *header-discordant* otherwise (18 patients).
  Breed, weight and sex are not part of this signal.
- **How the 18 candidates were chosen.** By the header rule above only, applied to all 187
  patients, without model outputs. The idea to compare header and folder came from inspecting
  the earlier study's persistent test-set errors; 4 of the 12 relabelled patients were among them.
- **Screening metrics (Tests 4–5).** For each screen (header rule; out-of-fold disagreement of a
  folder-trained model): number flagged, confirmed label errors among flagged (precision),
  reviews per confirmed error, and recall estimated only from the blind audit. Patients flagged
  by a model but never adjudicated are reported as unreviewed, so precision is a lower bound.
  Label-change effects on accuracy are reported as patient counts, not as inferential tests.
- **Audit endpoint.** The audit applies to the pool of 153 unflagged patients, not the archive.
  The sample is stratified (18 of 67 cats, 18 of 86 dogs), so the bound is computed for the
  stratum-weighted pool proportion: exact one-sided 95% bound with finite-population
  (hypergeometric) probabilities per stratum, maximizing the weighted error count subject to
  P(observed result) ≥ 0.05. Per-stratum Clopper–Pearson bounds are also reported. With zero
  discordances the pooled bound is 11/153 = 7.2%.
- **Audit material.** Response options Dog, Cat, Other, Cannot decide. In the copies sent to the
  reviewer, patient name and ID are replaced by the case code, all dates, times and birth dates are
  blanked, all UIDs are regenerated, private tags are removed; no institution, station or device
  serial number fields are present. OCR at native resolution on all 110 images found only lead
  side markers (R/L) and a ruler marker, no names, dates or species words.
- **Indeterminate patients.** The 2 patients adjudicated indeterminate (folder Dog; header Cat
  for one, Rodent for the other) are excluded from the primary analysis. Sensitivity analysis:
  counted as errors on all 187 patients.
- **Wording.** This plan is described as committed to the project repository (commit hashes),
  not as registered.

## Amendment 3 — 2026-11-25 (before the audit package is sent)

- **Adjudication detail.** For two of the 18 patients the veterinarian's first answers were
  equivocal ("indeterminate/dog", "dog/indeterminate"); when asked for a single value, the same
  veterinarian chose Indeterminate and Dog respectively. No one else made or changed a decision.
- **Reviewer.** The blind audit is performed by the same veterinarian who adjudicated the 18
  header-discordant patients. That reviewer has not seen model outputs.
- **Added set (flagged, never reviewed).** Patients for whom the patient-level out-of-fold
  prediction of the folder-trained M2 run **or** the folder-trained M0 run disagrees with the
  folder label, and whose `OtherPatientIDs` equals the folder species on every image (this
  excludes the 18 header-discordant patients). This gives 14 patients (M2 11, M0 6, both 3).
- **Overlap.** One of the 14 is already in the 36-patient random sample. It appears once in the
  package and is counted in both sets; the overlap is reported.
- **Package.** The 13 new patients are interleaved with the 36 in a new random order
  (`numpy.random.default_rng(2026112503)`), and all 49 cases are renumbered B01–B49 with the same
  de-identification, OCR check and response sheet. The reviewer is not told that the package
  contains two sets or which cases are flagged. The 36 are not redrawn; the earlier key is kept.
- **Endpoints.** The 36-patient stratified random sample and its stratified bound (Amendment 2)
  remain the only basis for recall and residual label noise among unflagged patients. The 14
  flagged patients give the precision of model flagging among header-concordant patients
  (confirmed errors / 14, with an exact interval), combined with the 18 header-discordant
  adjudications to give the overall precision and reviews per confirmed error of each screen.

## Amendment 4 — 2026-11-25 (Test 3 implementation, before any header baseline is fitted)

- **Adjudication process.** The veterinarian reviewed the 18 cases alone, in sheet order
  (A01–A18), using the images for every case and the clinical record for some cases (which ones
  was not recorded); duration was not recorded.
- **Splits.** Each regime reuses its own Test 2 folds: held-out fold, inner-validation patients
  (from `inner_val_images.csv`), and inner-training patients (the rest of the training fold).
- **Unit.** Header models are fitted on images (header values vary per image) and aggregated to
  patients by mean probability, like the pixel model.
- **Features.** kVp and log(ExposureInuAs) standardized on inner-training images; ProtocolName
  one-hot over the levels seen in inner training (unseen levels get all zeros). H2: log weight
  (standardized; missing set to the inner-training mean) + weight-missing indicator; sex as
  male (M, MC) / female / missing indicators. H3: two indicators, named dog breed and named cat
  breed (British Shorthair is the only cat breed); "Mixed / common" and blank count as no breed.
- **Regularization.** L2 logistic regression, C ∈ {0.001, 0.01, 0.1, 1, 10, 100}, chosen by
  image-level log loss on inner validation, then refitted on inner training with that C.
- **Combined.** To avoid using pixel predictions from models that saw the patient, the combined
  model is stacked on inner validation: features are the H3 logit (from the H3 model fitted on
  inner training) and the pixel logit of the fold's own network (inner-validation images were not
  used to fit that network); a logistic regression with C = 1 is fitted on inner-validation
  images and applied to held-out images.
- **Reporting.** Patient-level ROC-AUC and balanced accuracy (threshold 0.5) with 5000-resample
  patient bootstrap intervals (seed 42), shared resamples so that the differences pixels − H3 and
  combined − pixels are paired. Primary: M2, adjudicated labels; M0 and folder labels in the
  supplement.

## Amendment 5 — 2026-11-25 (after Test 3 results; before the blind audit is unblinded and before Test 6)

Added after seeing Test 3 (header-only H1 reached patient-level AUC 0.916). The first two
analyses are therefore **exploratory** and are labelled as such.

- **Pixel AUC conditional on H1.** Held-out patients are split into four strata by the quartiles
  of their out-of-fold H1 patient probability (quartiles of the pooled out-of-fold scores). In each
  stratum we report n, number of cats, H1 AUC and pixel AUC with 5000-resample patient-bootstrap
  intervals (strata with fewer than 5 patients of either species are reported without AUC).
  Interpretation: pixel AUC that stays high in strata where H1 does not discriminate means the
  pixels carry information beyond the acquisition parameters.
- **What H1 carries.** H1 is split into H1a (kVp and log exposure, continuous) and H1b
  (ProtocolName one-hot), fitted and scored exactly like H1 (Amendment 4). The ProtocolName values
  are numeric codes; we tabulate each code by species and report whether any code occurs in only
  one species.
- Both run for M2 and M0, adjudicated labels primary, folder labels secondary.
- **Test 6, added intensity perturbations** (pre-specified here, before any Test 6 run):
  per-image histogram matching to the mean histogram of the fold's training images; gamma
  γ ∈ {0.5, 0.75, 1.5, 2.0}; contrast scaling about the image mean by factor ∈ {0.5, 0.75, 1.25, 1.5};
  and one random-intensity condition with γ ~ U(0.5, 2) and contrast ~ U(0.5, 1.5) drawn per image
  (seed 42). All applied to [0, 1] intensities after the standard windowing, before resizing.

## Amendment 6 — 2026-11-25 (labels v2 and matched-coverage comparison; after the audit was scored, before Test 6 results)

- **Correction of the adjudicator (recorded 2026-11-26; the 2026-11-25 text above is left as written).** Amendment 1 states that one veterinarian adjudicated the 18 header-discordant patients. That attribution is wrong, as are the later sentences that give those decisions to the veterinarian (Amendments 3 and 4). The adjudication was made by the first author. A veterinarian independently re-reviewed the cases from the images only. The counts are unchanged: header correct 12, folder correct 4, indeterminate 2.
- **Labels v2.** Adjudicated labels (v1) updated with the outcome of the blind audit after
  re-examination with the clinical record. The three audit disagreements were all resolved in
  favour of the folder label, so v2 equals v1 for all 185 patients; the 2 indeterminate patients
  stay excluded. Seven header-concordant patients flagged only by the adjudicated-label models were
  neither sampled nor reviewed; they keep their folder label and are reported as unverified.
  Tests 4–5 are re-run against a v2 label file to confirm that the results are unchanged.
- **Matched-coverage comparison.** Because the 5%-risk thresholds give different coverage for
  different runs, comparisons are made at the same coverage: for c ∈ {0.70, 0.80, 0.90, 0.95, 1.00},
  the round(c·n) patients with the highest confidence (temperature-scaled as in Test 4; T = 1 as
  sensitivity) are accepted and the error rate among them is reported. Comparisons, all on the same
  185 patients scored against v2 labels, with paired patient-bootstrap intervals (5000 resamples,
  seed 42): M2 versus M0 (both trained on adjudicated labels); and, for each model, trained on
  adjudicated versus trained on folder labels.
- **Test 6 at matched coverage.** For every degradation condition, the same risk at coverage
  c ∈ {0.80, 0.90} is reported (per-fold temperatures from Test 5), next to the undegraded value.

## Amendment 8 — 2026-12-29 (revision after peer review; before the analyses listed below)

Amendment 7 is in `ANALYSIS_PLAN_CV.md`.

**State at the time of writing.** The analyses below were requested by the reviewers or
follow from their comments. All results of the submitted manuscript had been seen, as had the
adjudicated-label runs of the confirmatory cross-validation. The new analyses are therefore
exploratory.

**Corrections.**
- Amendment 3 states that the blind audit was performed by the veterinarian. This is wrong:
  it was performed by the first author, who had also made the folder labels. The audit
  measures intra-reader consistency, not label correctness.
- Adjudication case A10 (`Pisici/pt_fbfe5e92c1b110ea`) is a dog, according to the
  hospital record (poodle), the station field and the breed entry in the header. The first author
  and the veterinarian had both read it as a cat from the image. Corrected counts: folder wrong
  13/185, station field wrong 3/185. The image classifiers are re-scored, not retrained;
  header-based predictors are refitted.

**Analyses.**
1. *Unreviewed animals.* The 7 animals flagged only by adjudicated-label models are read blind
   by the first author, mixed in random order with 14 animals already read. No independent
   reader was available in the revision period.

**Addition to item 1 (before the key was opened).** The reading does not change any label.
An animal read differently from its folder, or as "cannot decide", stays unresolved until the
clinical record is available, and is counted as an error in the worst-case scenario.
2. *Error-rate scenarios.* Best and worst case for both sources on 187 animals, including the
   indeterminate and unreviewed animals and the audit upper limit.
3. *Calibration.* T = 1 becomes the main analysis. Sensitivity: temperature fitted on
   animal-level mean logits, and temperature for each fold fitted on the held-out predictions
   of the other four folds.
4. *Matched comparisons.* Dog-cat pairs, 1:1 without replacement, matched on weight (ratio at
   most 1.25) and, separately, on exposure (tube voltage within 5 kV and exposure ratio at
   most 1.25). AUC and accuracy for both networks.
5. *Images per animal.* Accuracy by number of images (1, 2-3, 4 or more). Animal-weighted
   training is run only if accuracy differs between groups by more than 5 percentage points
   with both networks.
6. *Network agreement.* Number of animals with the same and with different predictions.
7. *Degradations.* Downscaling by 16 and 32; noise and JPEG applied after resizing to the
   network input.
8. *Occlusion.* Body masked, then background masked; change in accuracy for both networks.
   Grad-CAM for a random sample (seed 42) and for all misclassified animals.
9. *Training labels.* ResNet-18 and EfficientNet-B0 trained on folder labels with the folds,
   seeds and settings of `cv_primary_splits/folds_rep0-2.json`, compared with the existing
   adjudicated-label runs. Class weights and early stopping use the training label; both
   regimes are scored on the corrected labels. This replaces the statement in
   `ANALYSIS_PLAN_CV.md` that the folder-label analysis is not repeated.

Intervals use 5000 animal-level bootstrap resamples (seed 42). An interval that contains zero
is reported as "no effect was detected", not as absence of an effect.

