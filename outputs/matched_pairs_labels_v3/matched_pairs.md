# Dog-cat matched pairs (labels_v3, T = 1)

Amendment 8, item 4. Pairs use header values only. Animal probability is the mean
image probability from held-out `oof_images.csv`. H1 is the existing out-of-fold
header score (kVp, log ExposureInuAs, ProtocolName).

Header fields: weight `PatientWeight`, kVp `KVP`, exposure `ExposureInuAs`.
The DICOM tag Exposure is absent on every image of the 185 animals. Exposure matching and H1 use ExposureInuAs, the field already used by header_baselines.py, header_audit.py and the preregistration.

Closeness: weight pairs minimise the sum of `|log(weight_dog / weight_cat)|`;
exposure pairs minimise the sum of `|ΔkVp| / 5 + |log(exposure_dog / exposure_cat)| / log(1.25)`.
The matching first maximises the number of pairs. The same pairs are used for M0 and M2.

An interval that contains 0.5 is reported as no difference detected.

## Weight matching (ratio at most 1.25)

- Eligible animals: 184 (105 dogs, 79 cats).
- Excluded for missing values: 1 (1 dogs, 0 cats).
- Pairs: 19. Unpaired eligible: 86 dogs, 60 cats.
- Mean pair distance: 0.0000; maximum pair distance: 0.0000.
- Errors among paired animals: M2 5/38, M0 4/38.
- Errors among eligible animals: M2 7/184, M0 10/184.

| Quantity | Before, dogs | Before, cats | After, dogs | After, cats |
|---|---|---|---|---|
| Weight (kg) median | 10 (n=105) | 4 (n=79) | 5 (n=19) | 5 (n=19) |
| kVp median | 58.5 (n=105) | 52.5 (n=79) | 51 (n=19) | 57 (n=19) |
| ExposureInuAs median | 160 (n=105) | 160 (n=79) | 160 (n=19) | 125 (n=19) |

| Score | Set | AUC [95% CI] | Accuracy [95% CI] | AUC note |
|---|---|---|---|---|
| M2 | eligible, before matching | 0.994 [0.986, 0.999] | 0.962 [0.935, 0.989] | interval excludes 0.5 |
| M2 | paired, after matching | 0.958 [0.900, 1.000] | 0.868 [0.763, 0.974] | interval excludes 0.5 |
| M0 | eligible, before matching | 0.986 [0.971, 0.998] | 0.946 [0.913, 0.973] | interval excludes 0.5 |
| M0 | paired, after matching | 0.958 [0.881, 1.000] | 0.895 [0.789, 0.974] | interval excludes 0.5 |
| weight | eligible, before matching | 0.063 [0.029, 0.101] | — | interval excludes 0.5 |
| weight | paired, after matching | 0.500 [0.500, 0.500] | — | no difference detected |
| H1_M2 | eligible, before matching | 0.921 [0.877, 0.961] | — | interval excludes 0.5 |
| H1_M2 | paired, after matching | 0.554 [0.421, 0.681] | — | no difference detected |
| H1_M0 | eligible, before matching | 0.921 [0.877, 0.961] | — | interval excludes 0.5 |
| H1_M0 | paired, after matching | 0.554 [0.421, 0.681] | — | no difference detected |
| kvp | eligible, before matching | 0.234 [0.162, 0.307] | — | interval excludes 0.5 |
| kvp | paired, after matching | 0.648 [0.501, 0.787] | — | interval excludes 0.5 |
| exposure | eligible, before matching | 0.396 [0.318, 0.478] | — | interval excludes 0.5 |
| exposure | paired, after matching | 0.331 [0.162, 0.517] | — | no difference detected |

## Exposure matching (|ΔkVp| at most 5 and exposure ratio at most 1.25)

- Eligible animals: 185 (106 dogs, 79 cats).
- Excluded for missing values: 0 (0 dogs, 0 cats).
- Pairs: 65. Unpaired eligible: 41 dogs, 14 cats.
- Mean pair distance: 0.7711; maximum pair distance: 2.0000.
- Errors among paired animals: M2 5/130, M0 7/130.
- Errors among eligible animals: M2 7/185, M0 11/185.

| Quantity | Before, dogs | Before, cats | After, dogs | After, cats |
|---|---|---|---|---|
| Weight (kg) median | 10 (n=105) | 4 (n=79) | 10 (n=65) | 4 (n=65) |
| kVp median | 58.5 (n=106) | 52.5 (n=79) | 56 (n=65) | 53 (n=65) |
| ExposureInuAs median | 160 (n=106) | 160 (n=79) | 160 (n=65) | 160 (n=65) |

| Score | Set | AUC [95% CI] | Accuracy [95% CI] | AUC note |
|---|---|---|---|---|
| M2 | eligible, before matching | 0.994 [0.986, 0.999] | 0.962 [0.930, 0.989] | interval excludes 0.5 |
| M2 | paired, after matching | 0.995 [0.986, 1.000] | 0.962 [0.923, 0.992] | interval excludes 0.5 |
| M0 | eligible, before matching | 0.985 [0.970, 0.997] | 0.941 [0.908, 0.973] | interval excludes 0.5 |
| M0 | paired, after matching | 0.983 [0.960, 0.998] | 0.946 [0.900, 0.985] | interval excludes 0.5 |
| weight | eligible, before matching | 0.063 [0.029, 0.101] | — | interval excludes 0.5 |
| weight | paired, after matching | 0.106 [0.056, 0.163] | — | interval excludes 0.5 |
| H1_M2 | eligible, before matching | 0.922 [0.878, 0.961] | — | interval excludes 0.5 |
| H1_M2 | paired, after matching | 0.881 [0.814, 0.939] | — | interval excludes 0.5 |
| H1_M0 | eligible, before matching | 0.922 [0.878, 0.961] | — | interval excludes 0.5 |
| H1_M0 | paired, after matching | 0.881 [0.814, 0.939] | — | interval excludes 0.5 |
| kvp | eligible, before matching | 0.233 [0.163, 0.305] | — | interval excludes 0.5 |
| kvp | paired, after matching | 0.327 [0.264, 0.379] | — | interval excludes 0.5 |
| exposure | eligible, before matching | 0.402 [0.322, 0.481] | — | interval excludes 0.5 |
| exposure | paired, after matching | 0.494 [0.457, 0.533] | — | no difference detected |

