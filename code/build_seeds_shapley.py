#!/usr/bin/env python3
"""tab:netscale on the 5-seed mean: per (group, seed) retrain the Rauchbauer held-out-participant source model
(same manifests as build_seeds.py; checkpoints were deleted after the Fig 2b transfer), then
 - Shapley coalitions for the two loso_mar arms it feeds -> outputs/interpretability_seeds/s<seed>/loso_mar_*
 - the two transfer evals again -> outputs/transfer_seeds_rerun/s<seed> (determinism check vs transfer_seeds)
Writes outputs/manifests/arr_s{G}_{seed}_{shapley,rerun}.csv. Seed 33 = block b."""
import csv
from pathlib import Path

ROOT = Path('/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI')
M = ROOT / 'outputs' / 'manifests'
SEEDS = [34, 35, 36, 37]
KEYS = {'1': 'mar_hh_primary_checkpoint_dir', '2': 's2_marseille_robot_checkpoint_dir'}

def load(n): return list(csv.DictReader(open(M / n)))
def save(n, rows):
    fields = list(rows[0]) + [k for k in ('set',) if k not in rows[0]]
    with open(M / n, 'w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=fields); w.writeheader(); w.writerows(rows)

for g, key in KEYS.items():
    sh0 = [r for r in load(f'arr_b{g}_shapley.csv') if Path(r['output_dir']).name.startswith('loso_mar_')]
    assert len(sh0) == 10, len(sh0)
    for s in SEEDS:
        tr = load(f'arr_s{g}_{s}_train.csv')
        cdir = tr[0]['output_dir'].rstrip('/') + '/' + tr[0]['run_name']
        ov = f'tribe.seed={s};paths.{key}={cdir}'
        sh = [{**r, 'seed': str(s), 'set': ov,
               'output_dir': str(ROOT / 'outputs/interpretability_seeds' / f's{s}' / Path(r['output_dir']).name)} for r in sh0]
        rr = [{**r, 'output_dir': str(ROOT / 'outputs/transfer_seeds_rerun' / f's{s}')} for r in load(f'arr_s{g}_{s}_transfer.csv')]
        assert all(r['set'] == ov for r in rr)
        save(f'arr_s{g}_{s}_shapley.csv', sh); save(f'arr_s{g}_{s}_rerun.csv', rr)
        print(g, s, cdir, len(sh), len(rr), sorted({Path(r['output_dir']).name for r in sh}))
