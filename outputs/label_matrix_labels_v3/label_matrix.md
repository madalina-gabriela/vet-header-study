# Training labels x evaluation labels (185 patients, 13 with changed label)

| Model | Trained on | Scored on | Accuracy | Balanced acc. | AUC | Errors |
|---|---|---|---|---|---|---|
| M2 | adjudicated | adjudicated | 0.962 [0.930, 0.989] | 0.964 [0.935, 0.989] | 0.994 [0.986, 0.999] | 7 |
| M2 | adjudicated | folder | 0.892 [0.843, 0.935] | 0.890 [0.843, 0.934] | 0.920 [0.873, 0.961] | 20 |
| M2 | folder | adjudicated | 0.941 [0.903, 0.973] | 0.945 [0.910, 0.975] | 0.989 [0.978, 0.997] | 11 |
| M2 | folder | folder | 0.870 [0.816, 0.919] | 0.870 [0.819, 0.916] | 0.920 [0.872, 0.960] | 24 |
| M0 | adjudicated | adjudicated | 0.941 [0.908, 0.973] | 0.940 [0.904, 0.973] | 0.985 [0.970, 0.997] | 11 |
| M0 | adjudicated | folder | 0.870 [0.822, 0.914] | 0.867 [0.816, 0.914] | 0.920 [0.874, 0.959] | 24 |
| M0 | folder | adjudicated | 0.951 [0.919, 0.978] | 0.953 [0.921, 0.981] | 0.976 [0.954, 0.992] | 9 |
| M0 | folder | folder | 0.892 [0.843, 0.935] | 0.890 [0.843, 0.934] | 0.908 [0.856, 0.952] | 20 |

| Model | Contrast | Metric | Difference [95% CI] |
|---|---|---|---|
| M2 | training effect (scored on adjudicated) | accuracy | +0.022 [-0.011, +0.054] |
| M2 | training effect (scored on adjudicated) | balanced_accuracy | +0.019 [-0.011, +0.051] |
| M2 | training effect (scored on adjudicated) | auc | +0.004 [-0.005, +0.015] |
| M2 | training effect (scored on folder) | accuracy | +0.022 [-0.011, +0.054] |
| M2 | training effect (scored on folder) | balanced_accuracy | +0.020 [-0.011, +0.052] |
| M2 | training effect (scored on folder) | auc | +0.000 [-0.023, +0.024] |
| M2 | scoring effect (folder-trained) | accuracy | +0.070 [+0.038, +0.108] |
| M2 | scoring effect (folder-trained) | balanced_accuracy | +0.075 [+0.039, +0.116] |
| M2 | scoring effect (folder-trained) | auc | +0.069 [+0.030, +0.115] |
| M2 | scoring effect (adjudicated-trained) | accuracy | +0.070 [+0.038, +0.108] |
| M2 | scoring effect (adjudicated-trained) | balanced_accuracy | +0.074 [+0.039, +0.114] |
| M2 | scoring effect (adjudicated-trained) | auc | +0.073 [+0.033, +0.120] |
| M0 | training effect (scored on adjudicated) | accuracy | -0.011 [-0.043, +0.022] |
| M0 | training effect (scored on adjudicated) | balanced_accuracy | -0.013 [-0.046, +0.020] |
| M0 | training effect (scored on adjudicated) | auc | +0.010 [-0.009, +0.030] |
| M0 | training effect (scored on folder) | accuracy | -0.022 [-0.054, +0.011] |
| M0 | training effect (scored on folder) | balanced_accuracy | -0.023 [-0.056, +0.009] |
| M0 | training effect (scored on folder) | auc | +0.012 [-0.018, +0.042] |
| M0 | scoring effect (folder-trained) | accuracy | +0.059 [+0.027, +0.097] |
| M0 | scoring effect (folder-trained) | balanced_accuracy | +0.063 [+0.025, +0.104] |
| M0 | scoring effect (folder-trained) | auc | +0.068 [+0.026, +0.117] |
| M0 | scoring effect (adjudicated-trained) | accuracy | +0.070 [+0.038, +0.108] |
| M0 | scoring effect (adjudicated-trained) | balanced_accuracy | +0.073 [+0.038, +0.113] |
| M0 | scoring effect (adjudicated-trained) | auc | +0.066 [+0.030, +0.110] |
