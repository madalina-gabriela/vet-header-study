# Training labels x evaluation labels (185 patients, 12 with changed label)

| Model | Trained on | Scored on | Accuracy | Balanced acc. | AUC | Errors |
|---|---|---|---|---|---|---|
| M2 | adjudicated | adjudicated | 0.957 [0.924, 0.984] | 0.957 [0.926, 0.984] | 0.981 [0.952, 0.998] | 8 |
| M2 | adjudicated | folder | 0.892 [0.843, 0.935] | 0.890 [0.843, 0.934] | 0.920 [0.873, 0.961] | 20 |
| M2 | folder | adjudicated | 0.935 [0.897, 0.968] | 0.938 [0.903, 0.971] | 0.977 [0.947, 0.996] | 12 |
| M2 | folder | folder | 0.870 [0.816, 0.919] | 0.870 [0.819, 0.916] | 0.920 [0.872, 0.960] | 24 |
| M0 | adjudicated | adjudicated | 0.935 [0.897, 0.968] | 0.934 [0.895, 0.968] | 0.980 [0.960, 0.995] | 12 |
| M0 | adjudicated | folder | 0.870 [0.822, 0.914] | 0.867 [0.816, 0.914] | 0.920 [0.874, 0.959] | 24 |
| M0 | folder | adjudicated | 0.946 [0.914, 0.978] | 0.946 [0.913, 0.978] | 0.963 [0.930, 0.989] | 10 |
| M0 | folder | folder | 0.892 [0.843, 0.935] | 0.890 [0.843, 0.934] | 0.908 [0.856, 0.952] | 20 |

| Model | Contrast | Metric | Difference [95% CI] |
|---|---|---|---|
| M2 | training effect (scored on adjudicated) | accuracy | +0.022 [-0.011, +0.054] |
| M2 | training effect (scored on adjudicated) | balanced_accuracy | +0.019 [-0.011, +0.051] |
| M2 | training effect (scored on adjudicated) | auc | +0.004 [-0.005, +0.015] |
| M2 | training effect (scored on folder) | accuracy | +0.022 [-0.011, +0.054] |
| M2 | training effect (scored on folder) | balanced_accuracy | +0.020 [-0.011, +0.052] |
| M2 | training effect (scored on folder) | auc | +0.000 [-0.023, +0.024] |
| M2 | scoring effect (folder-trained) | accuracy | +0.065 [+0.032, +0.103] |
| M2 | scoring effect (folder-trained) | balanced_accuracy | +0.068 [+0.034, +0.108] |
| M2 | scoring effect (folder-trained) | auc | +0.057 [+0.024, +0.097] |
| M2 | scoring effect (adjudicated-trained) | accuracy | +0.065 [+0.032, +0.103] |
| M2 | scoring effect (adjudicated-trained) | balanced_accuracy | +0.067 [+0.033, +0.107] |
| M2 | scoring effect (adjudicated-trained) | auc | +0.061 [+0.027, +0.103] |
| M0 | training effect (scored on adjudicated) | accuracy | -0.011 [-0.043, +0.022] |
| M0 | training effect (scored on adjudicated) | balanced_accuracy | -0.012 [-0.045, +0.021] |
| M0 | training effect (scored on adjudicated) | auc | +0.017 [-0.005, +0.041] |
| M0 | training effect (scored on folder) | accuracy | -0.022 [-0.054, +0.011] |
| M0 | training effect (scored on folder) | balanced_accuracy | -0.023 [-0.056, +0.009] |
| M0 | training effect (scored on folder) | auc | +0.012 [-0.018, +0.042] |
| M0 | scoring effect (folder-trained) | accuracy | +0.054 [+0.022, +0.092] |
| M0 | scoring effect (folder-trained) | balanced_accuracy | +0.056 [+0.021, +0.096] |
| M0 | scoring effect (folder-trained) | auc | +0.055 [+0.018, +0.098] |
| M0 | scoring effect (adjudicated-trained) | accuracy | +0.065 [+0.032, +0.103] |
| M0 | scoring effect (adjudicated-trained) | balanced_accuracy | +0.067 [+0.033, +0.105] |
| M0 | scoring effect (adjudicated-trained) | auc | +0.060 [+0.026, +0.102] |
