# Network agreement and images-per-animal groups (labels_v3)

Amendment 8, items 5 and 6. Scoring uses labels_v3 (185 animals), T = 1,
animal probability equal to the mean image probability, and threshold 0.5.
Predictions are the adjudicated Test 2 runs:
`outputs/cv/M0_adjudicated` and `outputs/cv/M2_adjudicated`.
No names are stored. Animal identifiers are the anonymized study ids.

## Agreement

Stated figures:

- The two networks give the same prediction for 169 of 185 animals (91.4%).
- Cohen's kappa 0.82.
- One single animal is misclassified by both networks.

Recomputed from the files:

- Same prediction: 169 of 185 animals (91.4%; exact 91.3513513514%).
- Different predictions: 16 of 185.
- Cohen's kappa of the two animal-level calls: 0.8243 (rounds to 0.82).
- Misclassified by both networks: 1 animal.
- Animal errors: M0 11/185, M2 7/185.

The three stated figures match the recomputed values.

## Groups

In this revision, groups are the Amendment 8 item 5 bins of images per animal:
1, 2-3, and 4 or more. That analysis was specified and had not been written
to an outputs folder. Accuracy below is animal accuracy in each bin.
Intervals are 5000 animal-level bootstrap resamples of the 185 animals,
seed 42. A resample that contains no animal from the bin is dropped for that bin.

Animals: 1 image, 10; 2-3 images, 123; 4 or more, 52.

| Model | Images per animal | n | Errors | Accuracy [95% CI] |
|---|---|---|---|---|
| M0 | 1 | 10 | 0 | 1.000 [1.000, 1.000] |
| M0 | 2-3 | 123 | 11 | 0.911 [0.858, 0.959] |
| M0 | 4 or more | 52 | 0 | 1.000 [1.000, 1.000] |
| M2 | 1 | 10 | 1 | 0.900 [0.667, 1.000] |
| M2 | 2-3 | 123 | 4 | 0.967 [0.934, 0.992] |
| M2 | 4 or more | 52 | 2 | 0.962 [0.900, 1.000] |

Difference between the highest and lowest group accuracy:

- M0: 8.94 percentage points (more than 5).
- M2: 6.75 percentage points (more than 5).

Amendment 8 item 5 therefore indicates animal-weighted training: the range exceeds 5 percentage points with both networks.
This report does not start that training.

Station, protocol, and weight were used as header features or matching
variables. They were not the group definition requested with the agreement figures.
