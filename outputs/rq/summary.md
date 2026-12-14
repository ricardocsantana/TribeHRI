# Analyses for the three research questions

## RQ2 --- is the other partner's data worth the same in both directions?

| contrast | Δz | 95% CI | t | p | d_z | n>0 |
|---|---|---|---|---|---|---|
| add, predicting human | +0.0390 | [+0.0326, +0.0455] | +11.71 | 2.05e-11 | +2.34 | 25/25 |
| add, predicting robot | +0.0568 | [+0.0472, +0.0674] | +10.84 | 1.00e-10 | +2.17 | 25/25 |
| substitute, predicting human | -0.0441 | [-0.0533, -0.0349] | -9.36 | 1.76e-09 | -1.87 | 1/25 |
| substitute, predicting robot | -0.0220 | [-0.0289, -0.0150] | -6.05 | 2.99e-06 | -1.21 | 5/25 |
| SYMMETRY of the add-gain | +0.0177 | [+0.0090, +0.0270] | +3.80 | 8.68e-04 | +0.76 | 18/25 |
| SYMMETRY of the substitute-cost | +0.0221 | [+0.0121, +0.0307] | +4.59 | 1.19e-04 | +0.92 | 22/25 |

## RQ3a --- per-participant Δvariability vs ΔShapley

| channel | n | mean log var ratio | mean ΔShapley | Spearman ρ | p |
|---|---|---|---|---|---|
| transcript | 25 | +0.321 | -0.0094 | -0.026 | 0.901 |
| partner's voice | 25 | +0.164 | +0.0068 | -0.019 | 0.927 |
| own voice | 25 | +0.028 | +0.0103 | -0.493 | 0.012 |
| partner's appearance | 25 | +1.080 | +0.0157 | -0.256 | 0.216 |

Pooled across channels (z-scored within channel): r = -0.133, permutation p = 0.1914, n = 100 participant-channel pairs.

## RQ3b --- does per-run variability predict per-run accuracy *within* condition?

Accuracy and video variability are both centred within participant x condition, so every slope below is a within-cell relationship and carries no between-condition information.

| sample | runs | slope | t | p | r |
|---|---|---|---|---|---|
| human runs only | 297 | -0.0176 | -0.68 | 0.498 | -0.039 |
| robot runs only | 295 | +0.0216 | +1.36 | 0.174 | +0.079 |
| both conditions | 592 | +0.0087 | +0.62 | 0.533 | +0.026 |

Between-condition separation on the same variable: Cohen's d = +3.35, AUC = 0.992 --- the conditions are strongly separable by video variability, which is why the within-condition slope is the informative statistic rather than a model with condition as a covariate.

