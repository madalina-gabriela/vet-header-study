# Tests 4 and 5 (patient level, out-of-fold)

| Run | T per fold | ECE before → after | Brier before → after | AURC [95% CI] | Errors |
|---|---|---|---|---|---|
| M2_adjudicated | 0.05, 1.11, 1.11, 0.56, 0.05 | 0.075 → 0.057 | 0.039 → 0.040 | 0.0157 [0.0011, 0.0514] | 7/185 |
| M0_adjudicated | 0.73, 0.69, 1.19, 0.74, 0.43 | 0.065 → 0.045 | 0.050 → 0.049 | 0.0122 [0.0026, 0.0279] | 11/185 |

Coverage at 5% target risk (threshold chosen on inner validation, applied to held-out fold):

| Run | Accepted (coverage) | Errors accepted | One-sided 95% CP upper | Risk ≤ 5% shown | Deferred | Errors among deferred | Deferred per error |
|---|---|---|---|---|---|---|---|
| M2_adjudicated | 170 (91.9%) | 3 | 0.045 | yes | 15 | 4 | 3.8 |
| M0_adjudicated | 177 (95.7%) | 8 | 0.080 | no | 8 | 3 | 2.7 |
