#!/usr/bin/env python
"""tab:netscale, Rauchbauer columns on the 5-seed mean (seed 33 = outputs/interpretability, 34-37 =
outputs/interpretability_seeds/s<seed>). Per participant and seed: cortex-mean Fisher-z of v(full) and v(empty)
(same reader and guards as net_contrasts.py); averaged over seeds per participant; then net_contrasts part A
unchanged. NeuroEngage columns are single-seed and are taken from net_transfer_costs.csv as they are."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path('/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI')
sys.path.insert(0, str(ROOT / 'code'))
from experiment4_maps import load_arm  # noqa: E402
SEEDS = [33, 34, 35, 36, 37]
COLUMNS = [('Rauchbauer, predicting human', 'loso_mar_h2h', 'loso_mar_r2h'),
           ('Rauchbauer, predicting robot', 'loso_mar_r2r', 'loso_mar_h2r')]
def arm(name, seed):
    cell = name if seed == 33 else f'../interpretability_seeds/s{seed}/{name}'
    subj, full, empty = load_arm(cell)
    return pd.DataFrame({'full': np.nanmean(full, 1), 'empty': np.nanmean(empty, 1)}, index=subj)
def seedmean(name):
    frames = [arm(name, s) for s in SEEDS]
    idx = sorted(set.intersection(*[set(f.index) for f in frames]))
    assert all(len(f) == len(idx) for f in frames), [len(f) for f in frames]
    per_seed = pd.DataFrame({s: f.loc[idx, 'full'] for s, f in zip(SEEDS, frames)})
    print(f'  {name}: per-seed mean v(full) ' + ' '.join(f'{v:.4f}' for v in per_seed.mean()))
    return sum(f.loc[idx] for f in frames) / len(frames)
rows = []
for label, m_arm, x_arm in COLUMNS:
    M, X = seedmean(m_arm), seedmean(x_arm)
    shared = sorted(set(M.index) & set(X.index)); M, X = M.loc[shared], X.loc[shared]
    m_net, x_net = M['full'] - M['empty'], X['full'] - X['empty']
    raw_cost, net_cost = M['full'] - X['full'], m_net - x_net
    p_raw = stats.ttest_rel(M['full'], X['full']).pvalue; p_net = stats.ttest_rel(m_net, x_net).pvalue
    r = dict(column=label, n=len(shared), matched_raw=M['full'].mean(), matched_floor=M['empty'].mean(), matched_net=m_net.mean(),
             mismatched_raw=X['full'].mean(), mismatched_floor=X['empty'].mean(),
             raw_rel=100 * raw_cost.mean() / M['full'].mean(), net_rel=100 * net_cost.mean() / m_net.mean(),
             raw_cost=raw_cost.mean(), net_cost=net_cost.mean(), p_raw=p_raw, p_net=p_net,
             net_dz=net_cost.mean() / net_cost.std(ddof=1), net_ahead=int((net_cost > 0).sum()))
    rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
out = ROOT / 'outputs' / 'net_contrasts' / 'net_transfer_costs_5seed.csv'
pd.DataFrame(rows).to_csv(out, index=False); print('wrote', out)
