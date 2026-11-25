# Tests 4 and 5 (patient level, out-of-fold)

| Run | T per fold | ECE before → after | Brier before → after | AURC [95% CI] | Errors |
|---|---|---|---|---|---|
| M2_adjudicated | 1.00, 1.00, 1.00, 1.00, 1.00 | 0.069 → 0.069 | 0.044 → 0.044 | 0.0152 [0.0015, 0.0405] | 8/185 |
| M0_adjudicated | 1.00, 1.00, 1.00, 1.00, 1.00 | 0.060 → 0.060 | 0.054 → 0.054 | 0.0114 [0.0036, 0.0230] | 12/185 |
| M2_folder | 1.00, 1.00, 1.00, 1.00, 1.00 | 0.049 → 0.049 | 0.103 → 0.103 | 0.0778 [0.0307, 0.1395] | 26/187 |
| M0_folder | 1.00, 1.00, 1.00, 1.00, 1.00 | 0.074 → 0.074 | 0.109 → 0.109 | 0.0983 [0.0393, 0.1699] | 21/187 |

Coverage at 5% target risk (threshold chosen on inner validation, applied to held-out fold):

| Run | Accepted (coverage) | Errors accepted | One-sided 95% CP upper | Risk ≤ 5% shown | Deferred | Errors among deferred | Deferred per error |
|---|---|---|---|---|---|---|---|
| M2_adjudicated | 166 (89.7%) | 2 | 0.037 | yes | 19 | 6 | 3.2 |
| M0_adjudicated | 179 (96.8%) | 9 | 0.086 | no | 6 | 3 | 2.0 |
| M2_folder | 147 (78.6%) | 15 | 0.153 | no | 40 | 11 | 3.6 |
| M0_folder | 117 (62.6%) | 15 | 0.191 | no | 70 | 6 | 11.7 |
