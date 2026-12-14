# Condition separability of the model's inputs

`d` = distance between condition centroids / RMS within-condition spread, on per-dimension z-scored run-mean embeddings.

## Marseille

| modality | dim | runs H/R | d (corpus) | d (per subject) | between-subject spread | LOSO decoding | chance |
|---|---|---|---|---|---|---|---|
| partner's appearance | 2816 | 297/295 | 1.587 | 5.751 ± 0.337 (n=25) | 37.733 | 1.000 | 0.502 |
| partner's voice | 2048 | 297/295 | 0.958 | 1.612 ± 0.084 (n=25) | 26.233 | 0.993 | 0.502 |
| text | 6144 | 297/295 | 0.939 | 1.203 ± 0.066 (n=25) | 36.278 | 0.856 | 0.502 |
| own voice | 2048 | 297/295 | 0.154 | 0.538 ± 0.034 (n=25) | 32.532 | 0.542 | 0.502 |

## NeuroEngage

| modality | dim | runs H/R | d (corpus) | d (per subject) | between-subject spread | LOSO decoding | chance |
|---|---|---|---|---|---|---|---|
| partner's appearance | 2816 | 78/56 | 3.625 | -- | 24.226 | 1.000 | 0.582 |
| partner's voice | 2048 | 78/56 | 1.085 | -- | 30.615 | 0.933 | 0.582 |
| text | 6144 | 78/56 | 0.936 | -- | 42.225 | 0.910 | 0.582 |
| own voice | 2048 | 78/56 | 0.285 | -- | 39.010 | 0.582 | 0.582 |

## Richness (is there simply less to explain in one condition?)

| corpus | modality | measure | human | robot | H/R | paired t | H higher |
|---|---|---|---|---|---|---|---|
| Marseille | text | temporal_variance | 1.589 | 1.169 | 1.359 | 7.52 | 23/25 |
| Marseille | text | participation_ratio | 2.101 | 1.864 | 1.127 | 5.74 | 23/25 |
| Marseille | partner's voice | temporal_variance | 0.251 | 0.213 | 1.178 | 17.84 | 25/25 |
| Marseille | partner's voice | participation_ratio | 15.46 | 14.7 | 1.051 | 2.50 | 17/25 |
| Marseille | own voice | temporal_variance | 0.2368 | 0.2308 | 1.026 | 2.86 | 17/25 |
| Marseille | own voice | participation_ratio | 13.11 | 12.57 | 1.043 | 2.25 | 17/25 |
| Marseille | partner's appearance | temporal_variance | 0.08254 | 0.03228 | 2.557 | 7.68 | 23/25 |
| Marseille | partner's appearance | participation_ratio | 3.384 | 2.04 | 1.659 | 14.38 | 24/25 |
| NeuroEngage | text | temporal_variance | 0.3858 | 0.3675 | 1.050 | -- | -- |
| NeuroEngage | text | participation_ratio | 4.526 | 4.34 | 1.043 | -- | -- |
| NeuroEngage | partner's voice | temporal_variance | 0.2755 | 0.2439 | 1.129 | -- | -- |
| NeuroEngage | partner's voice | participation_ratio | 15.66 | 15.16 | 1.033 | -- | -- |
| NeuroEngage | own voice | temporal_variance | 0.2433 | 0.2383 | 1.021 | -- | -- |
| NeuroEngage | own voice | participation_ratio | 10.89 | 9.927 | 1.097 | -- | -- |
| NeuroEngage | partner's appearance | temporal_variance | 0.2434 | 0.1592 | 1.529 | -- | -- |
| NeuroEngage | partner's appearance | participation_ratio | 2.563 | 2.134 | 1.201 | -- | -- |
