#!/usr/bin/env python
"""Seed-mean table for the four Rauchbauer held-out-participant arms (Fig 2b, tab:transfer).
Reads outputs/tables/arr_tr_subject_means.csv (seed 33) and arr_trs<seed>_subject_means.csv (34-37, aggregated from
outputs/transfer_seeds/s<seed>), averages each row on the Fisher-z scale across the five seeds, and writes
arr_trseed_subject_means.csv = arr_tr with those four conditions replaced. Every other arm is untouched."""
from pathlib import Path
import numpy as np, pandas as pd
T = Path('/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/outputs/tables')
CONDS = ['mar_hh_loso_avgsubj', 's2mar_rev_zeroshot_mar_hh', 's1mar_zeroshot_marseille_robot', 's2_mar_robot_avgsubj']
KEY = ['dataset', 'condition', 'subject', 'metric', 'network', 'eval_state']
base = pd.read_csv(T / 'arr_tr_subject_means.csv')
frames = [base[base.condition.isin(CONDS)]] + [pd.read_csv(T / f'arr_trs{s}_subject_means.csv') for s in (34, 35, 36, 37)]
frames = [f[f.condition.isin(CONDS)][KEY + ['value']].assign(network=lambda d: d.network.astype(str)) for f in frames]
allz = pd.concat(frames)
allz['z'] = np.arctanh(allz.value.astype(float).clip(-.999999, .999999))
g = allz.groupby(KEY)
mean = g.z.mean().pipe(np.tanh).rename('value').reset_index()
n = g.z.size()
assert (n == 5).all(), n[n != 5].head()
rest = base[~base.condition.isin(CONDS)]
cols = [c for c in base.columns if c not in KEY + ['value']]
if cols:  # carry any extra columns from the seed-33 rows
    extra = base[base.condition.isin(CONDS)].assign(network=lambda d: d.network.astype(str))[KEY + cols]
    mean = mean.merge(extra, on=KEY, how='left')
out = pd.concat([rest.assign(network=rest.network.astype(str)), mean[base.columns]], ignore_index=True)
out.to_csv(T / 'arr_trseed_subject_means.csv', index=False)
w = mean[(mean.network == 'all') & (mean.eval_state == 'all') & (mean.metric == 'vertexwise_correlation')]
print(w.groupby('condition').value.agg(['mean', 'size']).round(4))
