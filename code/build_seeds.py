#!/usr/bin/env python3
"""Fig 2b seed check: retrain the two Rauchbauer held-out-participant source models with extra seeds.
For each group (1 human-trained, 2 robot-trained) and seed: train 5 folds under run_name <train>_s<seed>
with tribe.seed=<seed>, then the two transfer evals per fold reading that run's checkpoints
(paths.<key> override), written to outputs/transfer_seeds/s<seed>/<condition>/fold-k. Seed 33 = block b.
Writes outputs/manifests/arr_s{G}_{seed}_{train,transfer}.csv."""
import csv
from pathlib import Path

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
M = ROOT / "outputs" / "manifests"
SEEDS = [34, 35, 36, 37]
GROUPS = {"1": ("s1src_marseille_human_primary", "mar_hh_primary_checkpoint_dir"),
          "2": ("s2_hronly_marseille_robot", "s2_marseille_robot_checkpoint_dir")}

def load(n): return list(csv.DictReader(open(M / n)))
def save(n, rows):
    with open(M / n, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

for g, (train, key) in GROUPS.items():
    tr0, tf0 = load(f"arr_b{g}_train.csv"), load(f"arr_b{g}_transfer.csv")
    assert len(tr0) == 5 and len(tf0) == 10 and all(r["run_name"] == train for r in tr0)
    for s in SEEDS:
        run = f"{train}_s{s}"
        tr = [{**r, "run_name": run, "seed": str(s), "set": f"tribe.seed={s}"} for r in tr0]
        cdir = f"{tr0[0]['output_dir'].rstrip('/')}/{run}"
        tf = [{**r, "seed": str(s), "output_dir": str(ROOT / "outputs/transfer_seeds" / f"s{s}"),
               "set": f"tribe.seed={s};paths.{key}={cdir}"} for r in tf0]
        save(f"arr_s{g}_{s}_train.csv", tr); save(f"arr_s{g}_{s}_transfer.csv", tf)
        print(g, s, run, cdir, len(tr), len(tf))
