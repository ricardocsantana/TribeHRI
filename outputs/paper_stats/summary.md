# Subject-level contrasts, intervals and equivalence tests

Fisher-z of all-timepoint vertexwise r; participant = unit of replication; 20000 percentile bootstrap draws; equivalence margin 0.02 in z (the smallest effect the paper claims).

`min margin` = the smallest equivalence margin at which this contrast would be declared equivalent (larger absolute bound of the 90% CI).

| contrast | left r | right r | Δz | 95% CI | p | effect | fav. | TOST p | equiv? | min margin |
|---|---|---|---|---|---|---|---|---|---|---|
| mar_deficit_human | 0.2620 | 0.1874 | +0.0786 | [+0.0622, +0.0961] | 4.33e-09 | +1.78 | 25/25 | 1.000 | no | 0.0931 |
| mar_deficit_robot | 0.2245 | 0.2042 | +0.0213 | [+0.0100, +0.0330] | 1.55e-03 | +0.71 | 20/25 | 0.585 | no | 0.0311 |
| mar_cond_pooled | 0.2887 | 0.2693 | +0.0211 | [-0.0006, +0.0437] | 8.00e-02 | +0.37 | 16/25 | 0.537 | no | 0.0404 |
| mar_pool_gain_human | 0.2887 | 0.2620 | +0.0290 | [+0.0224, +0.0357] | 1.48e-08 | +1.67 | 25/25 | 0.992 | no | 0.0346 |
| mar_pool_gain_robot | 0.2693 | 0.2245 | +0.0477 | [+0.0382, +0.0576] | 1.42e-09 | +1.89 | 25/25 | 1.000 | no | 0.0559 |
| ne_condition_matched *(null claim)* | 0.1879 | 0.1829 | +0.0052 | [-0.0319, +0.0427] | 7.90e-01 | +0.08 | -- | 0.226 | no | 0.0369 |
| ne_cond_pooled *(null claim)* | 0.1871 | 0.1823 | +0.0050 | [-0.0314, +0.0429] | 7.99e-01 | +0.08 | -- | 0.221 | no | 0.0364 |
| ne_pool_gain_human *(null claim)* | 0.1871 | 0.1879 | -0.0008 | [-0.0031, +0.0015] | 5.18e-01 | -0.13 | 16/26 | 0.000 | YES | 0.0027 |
| ne_pool_gain_robot *(null claim)* | 0.1823 | 0.1829 | -0.0005 | [-0.0045, +0.0036] | 8.04e-01 | -0.06 | 9/19 | 0.000 | YES | 0.0039 |
| mar_loso_deficit_human | 0.1743 | 0.1365 | +0.0387 | [+0.0249, +0.0524] | 2.05e-04 | +1.46 | 12/13 | 0.987 | no | 0.0503 |
| mar_loso_deficit_robot *(null claim)* | 0.1557 | 0.1342 | +0.0220 | [+0.0096, +0.0353] | 8.88e-03 | +0.92 | 9/12 | 0.610 | no | 0.0332 |
| ne_loso_deficit_human *(null claim)* | 0.0758 | 0.0797 | -0.0039 | [-0.0226, +0.0131] | 6.79e-01 | -0.08 | 17/26 | 0.049 | YES | 0.0197 |
| ne_loso_deficit_robot *(null claim)* | 0.1024 | 0.0910 | +0.0115 | [-0.0011, +0.0245] | 1.02e-01 | +0.40 | 14/19 | 0.110 | no | 0.0224 |
| ne_regime_gap | 0.1879 | 0.0758 | +0.1142 | [+0.0892, +0.1434] | 2.13e-08 | +1.58 | 26/26 | 1.000 | no | 0.1383 |
| mar_transfer_free *(null claim)* | 0.1342 | 0.1557 | -0.0220 | [-0.0357, -0.0098] | 8.88e-03 | -0.92 | 3/12 | 0.610 | no | 0.0334 |
| ne_transfer_free *(null claim)* | 0.0910 | 0.1024 | -0.0115 | [-0.0246, +0.0011] | 1.02e-01 | -0.40 | 5/19 | 0.110 | no | 0.0224 |
| mar_interaction | -- | 0.1958 | +0.0500 | [+0.0385, +0.0623] | 2.52e-08 | +1.62 | 24/25 | 1.000 | no | 0.0602 |
| mar_main_training | -- | 0.2060 | +0.0287 | [+0.0205, +0.0369] | 7.08e-07 | +1.33 | 23/25 | 0.972 | no | 0.0356 |
| mar_main_testset *(null claim)* | -- | 0.2144 | +0.0112 | [-0.0068, +0.0292] | 2.53e-01 | +0.23 | 13/25 | 0.181 | no | 0.0267 |

## Claims asserted as null

- **ne_condition_matched** — NE LORO diagonals: is robot conversation harder to encode?: Δz = +0.0052 [-0.0319, +0.0427], p = 0.790; NOT equivalent at 0.02; needs a margin of 0.037.
- **ne_cond_pooled** — NE condition effect with training held neutral: Δz = +0.0050 [-0.0314, +0.0429], p = 0.799; NOT equivalent at 0.02; needs a margin of 0.036.
- **ne_pool_gain_human** — NE pooled vs human-only training, predicting human: Δz = -0.0008 [-0.0031, +0.0015], p = 0.518; equivalent at the pre-registered margin.
- **ne_pool_gain_robot** — NE pooled vs robot-only training, predicting robot: Δz = -0.0005 [-0.0045, +0.0036], p = 0.804; equivalent at the pre-registered margin.
- **mar_loso_deficit_robot** — LOSO, predicting robot: matched vs mismatched training: Δz = +0.0220 [+0.0096, +0.0353], p = 0.009; NOT equivalent at 0.02; needs a margin of 0.033.
- **ne_loso_deficit_human** — NE LOSO, predicting human: matched vs mismatched: Δz = -0.0039 [-0.0226, +0.0131], p = 0.679; equivalent at the pre-registered margin.
- **ne_loso_deficit_robot** — NE LOSO, predicting robot: matched vs mismatched: Δz = +0.0115 [-0.0011, +0.0245], p = 0.102; NOT equivalent at 0.02; needs a margin of 0.022.
- **mar_transfer_free** — MAR: human-trained zero-shot vs robot-trained, on robot data: Δz = -0.0220 [-0.0357, -0.0098], p = 0.009; NOT equivalent at 0.02; needs a margin of 0.033.
- **ne_transfer_free** — NE: human-trained zero-shot vs robot-trained, on robot data: Δz = -0.0115 [-0.0246, +0.0011], p = 0.102; NOT equivalent at 0.02; needs a margin of 0.022.
- **mar_main_testset** — human vs robot test data, averaged over both models: Δz = +0.0112 [-0.0068, +0.0292], p = 0.253; NOT equivalent at 0.02; needs a margin of 0.027.
