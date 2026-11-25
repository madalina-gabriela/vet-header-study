# Tests 4 and 5 (patient level, out-of-fold)

| Run | T per fold | ECE before → after | Brier before → after | AURC [95% CI] | Errors |
|---|---|---|---|---|---|
| M2_adjudicated | 0.05, 1.11, 1.24, 0.80, 0.05 | 0.069 → 0.056 | 0.044 → 0.047 | 0.0273 [0.0024, 0.0742] | 8/185 |
| M0_adjudicated | 0.73, 0.69, 1.31, 0.96, 0.43 | 0.060 → 0.043 | 0.054 → 0.055 | 0.0170 [0.0042, 0.0370] | 12/185 |

Coverage at 5% target risk (threshold chosen on inner validation, applied to held-out fold):

| Run | Accepted (coverage) | Errors accepted | One-sided 95% CP upper | Risk ≤ 5% shown | Deferred | Errors among deferred | Deferred per error |
|---|---|---|---|---|---|---|---|
| M2_adjudicated | 167 (90.3%) | 2 | 0.037 | yes | 18 | 6 | 3.0 |
| M0_adjudicated | 177 (95.7%) | 9 | 0.087 | no | 8 | 3 | 2.7 |
