# Grad-CAM activation density, own mask versus 20 other masks

One image per animal, seed 42. Density is activation inside the mask divided by the mask area.
The interval is the 95% animal bootstrap interval of the mean difference.

| Model | Own density | Other-mask density | Difference [95% CI] |
|---|---|---|---|
| M2 | 0.3137 | 0.2203 | +0.0934 [+0.0821, +0.1056] |
| M0 | 0.4603 | 0.3709 | +0.0894 [+0.0778, +0.1014] |
