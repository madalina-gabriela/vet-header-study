# Tests 4 and 5 (patient level, out-of-fold)

| Run | T per fold | ECE before → after | Brier before → after | AURC [95% CI] | Errors |
|---|---|---|---|---|---|
| M2_adjudicated | 1.00, 1.00, 1.00, 1.00, 1.00 | 0.075 → 0.075 | 0.039 → 0.039 | 0.0046 [0.0008, 0.0108] | 7/185 |
| M0_adjudicated | 1.00, 1.00, 1.00, 1.00, 1.00 | 0.065 → 0.065 | 0.050 → 0.050 | 0.0085 [0.0023, 0.0173] | 11/185 |

Coverage at 5% target risk (threshold chosen on inner validation, applied to held-out fold):

| Run | Accepted (coverage) | Errors accepted | One-sided 95% CP upper | Risk ≤ 5% shown | Deferred | Errors among deferred | Deferred per error |
|---|---|---|---|---|---|---|---|
| M2_adjudicated | 169 (91.4%) | 3 | 0.045 | yes | 16 | 4 | 4.0 |
| M0_adjudicated | 179 (96.8%) | 8 | 0.079 | no | 6 | 3 | 2.0 |
