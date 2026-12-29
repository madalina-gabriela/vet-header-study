# Training-label comparison scored on labels_v3

Animal score is the mean image probability. Accuracy and AUC are the mean across the three repetitions.
The interval is the 95% animal bootstrap interval of that mean. Difference is folder training minus adjudicated training.

| Model | Trained on | Accuracy | AUC |
|---|---|---|---|
| M0 | adjudicated | 0.950 [0.924, 0.973] | 0.991 [0.982, 0.997] |
| M2 | adjudicated | 0.960 [0.935, 0.982] | 0.994 [0.988, 0.999] |
| M0 | folder | 0.914 [0.879, 0.944] | 0.971 [0.953, 0.986] |
| M2 | folder | 0.942 [0.912, 0.969] | 0.986 [0.973, 0.995] |

| Model | Difference | Accuracy | AUC |
|---|---|---|---|
| M0 | folder − adjudicated | -0.036 [-0.061, -0.013] | -0.020 [-0.032, -0.009] |
| M2 | folder − adjudicated | -0.018 [-0.041, +0.004] | -0.009 [-0.018, -0.002] |
