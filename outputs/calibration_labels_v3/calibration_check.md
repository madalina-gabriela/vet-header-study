# Calibration check (labels_v3): temperature fitting variants

Reviewer comments R1.2 and R3.5; Amendment 8, item 3.
Question: can the unstable temperature (values at the 0.05 search limit) be repaired if temperature is fitted differently?

Scoring uses labels_v3 (185 animals). The binary image logit is `logit_cat - logit_dog`,
the same contrast as `selective_calibration.read`. Temperature is the NLL fit of
`selective_calibration.fit_temperature` (bounded search on log T in [-3, 3], so the
lower limit is exp(-3) = 0.049787, reported as 0.05). ECE uses 10 equal-width bins.
Brier score is the mean squared error of P(cat). Errors are animal-level misclassifications
at threshold 0.5.

Primary T = 1 keeps the study rule: animal probability is the mean of image probabilities.
The mean-logit T = 1 row uses P = sigmoid(mean logit) so that T = 1 can be compared with
variants (a) and (b), whose animal probability is sigmoid(mean logit / T).

## Verification against test4_test5_labels_v3

- M2_adjudicated: matched (25 checks). Temperatures 0.05, 1.11, 1.11, 0.56, 0.05.
- M0_adjudicated: matched (25 checks). Temperatures 0.73, 0.69, 1.19, 0.74, 0.43.

The old variant reproduced temperatures, patient and image ECE and Brier, error counts,
risk-coverage thresholds, AURC point values, and coverage at 5% target risk.
T = 1 mean-probability ECE, Brier and errors also matched `test4_test5_no_temperature_labels_v3`.
Bootstrap intervals were not recomputed.

## M2_adjudicated

| Variant | T per fold | n at 0.05 | ECE | Brier | Errors |
|---|---|---|---|---|---|
| T=1 mean probability (primary) | 1.00; 1.00; 1.00; 1.00; 1.00 | 0 | 0.075 | 0.039 | 7/185 |
| T=1 mean logit | 1.00; 1.00; 1.00; 1.00; 1.00 | 0 | 0.057 | 0.034 | 8/185 |
| Old: T on inner-validation images | 0.05; 1.11; 1.11; 0.56; 0.05 | 2 | 0.057 | 0.040 | 7/185 |
| (a) T on inner-validation animal mean logits | 0.06; 0.70; 0.30; 0.05; 0.07 | 1 | 0.045 | 0.037 | 8/185 |
| (b) crossed T on other folds' held-out animal mean logits | 0.67; 0.68; 0.68; 0.71; 0.47 | 0 | 0.039 | 0.035 | 8/185 |

Mean-probability T = 1 and mean-logit T = 1 differ: yes. Maximum absolute probability difference 0.271; 175 animals have different probabilities; 1 animal has different threshold-0.5 decisions.

## M0_adjudicated

| Variant | T per fold | n at 0.05 | ECE | Brier | Errors |
|---|---|---|---|---|---|
| T=1 mean probability (primary) | 1.00; 1.00; 1.00; 1.00; 1.00 | 0 | 0.065 | 0.050 | 11/185 |
| T=1 mean logit | 1.00; 1.00; 1.00; 1.00; 1.00 | 0 | 0.059 | 0.048 | 11/185 |
| Old: T on inner-validation images | 0.73; 0.69; 1.19; 0.74; 0.43 | 0 | 0.045 | 0.049 | 11/185 |
| (a) T on inner-validation animal mean logits | 0.05; 0.05; 0.24; 0.57; 0.05 | 3 | 0.062 | 0.060 | 11/185 |
| (b) crossed T on other folds' held-out animal mean logits | 0.81; 0.78; 0.87; 0.76; 0.76 | 0 | 0.031 | 0.048 | 11/185 |

Mean-probability T = 1 and mean-logit T = 1 differ: yes. Maximum absolute probability difference 0.429; 175 animals have different probabilities; 2 animals have different threshold-0.5 decisions.

## Does 0.05 still occur?

- Variant (a): M2 1 of 5 temperatures at the limit; M0 3 of 5.
- Variant (b): M2 0 of 5 temperatures at the limit; M0 0 of 5.

Fitting T on animal mean logits of inner validation does not remove the 0.05 limit.
Fitting each fold's T on the held-out animal mean logits of the other four folds does not hit that limit.

## Definitions chosen

- Averaged logit: `logit_cat - logit_dog` on each image, then the arithmetic mean of those image logits.
- labels_v3 replaces the `label` column stored in the image CSVs (one animal differs).
- Variant (b) uses the existing held-out predictions: each of the other four folds contributes
  the out-of-fold animal mean logits of that fold's model. The scored fold is excluded from the fit.
- A temperature is counted at the 0.05 limit when it equals exp(-3) within 1e-6.
