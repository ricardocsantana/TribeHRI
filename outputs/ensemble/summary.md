# Ensemble of two specialists vs one jointly-trained model

Scoring validated against the pipeline's own per-run values (worst |diff| = 7.9e-08 over 1776 run-scores).

| predicting | matched only | mismatched only | ensemble of the two | pooled | pooled − ensemble | p |
|---|---|---|---|---|---|---|
| human | 0.2590 | 0.1834 | 0.2606 | 0.2947 | +0.0370 (d_z +1.87, 25/25) | 1.85e-09 |
| robot | 0.2211 | 0.2017 | 0.2398 | 0.2741 | +0.0369 (d_z +1.54, 25/25) | 6.44e-08 |
