# Tests 4 and 5 (patient level, out-of-fold)

| Run | T per fold | ECE before → after | Brier before → after | AURC [95% CI] | Errors |
|---|---|---|---|---|---|
| M2_adjudicated | 0.05, 1.11, 1.24, 0.80, 0.05 | 0.069 → 0.056 | 0.044 → 0.047 | 0.0273 [0.0024, 0.0742] | 8/185 |
| M0_adjudicated | 0.73, 0.69, 1.31, 0.96, 0.43 | 0.060 → 0.043 | 0.054 → 0.055 | 0.0170 [0.0042, 0.0370] | 12/185 |
| M2_folder | 0.65, 1.68, 0.87, 0.72, 1.38 | 0.049 → 0.042 | 0.103 → 0.107 | 0.0717 [0.0340, 0.1193] | 27/187 |
| M0_folder | 0.81, 2.46, 1.58, 1.06, 1.26 | 0.074 → 0.085 | 0.109 → 0.111 | 0.0990 [0.0401, 0.1709] | 21/187 |

Coverage at 5% target risk (threshold chosen on inner validation, applied to held-out fold):

| Run | Accepted (coverage) | Errors accepted | One-sided 95% CP upper | Risk ≤ 5% shown | Deferred | Errors among deferred | Deferred per error |
|---|---|---|---|---|---|---|---|
| M2_adjudicated | 167 (90.3%) | 2 | 0.037 | yes | 18 | 6 | 3.0 |
| M0_adjudicated | 177 (95.7%) | 9 | 0.087 | no | 8 | 3 | 2.7 |
| M2_folder | 148 (79.1%) | 16 | 0.160 | no | 39 | 11 | 3.5 |
| M0_folder | 120 (64.2%) | 15 | 0.186 | no | 67 | 6 | 11.2 |
