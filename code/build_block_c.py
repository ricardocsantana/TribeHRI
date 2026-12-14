#!/usr/bin/env python3
"""Build Arrhenius manifests for block c (Table 2: pooled single-corpus and joint models, held-out participants).

One group per trained source model; each group = train -> evals -> Shapley -> delete checkpoints,
so at most one source model's 5 checkpoints (~25 GB) are on disk at a time.
Rows are taken from the last Berzelius manifests (which list every arm) and path-rewritten.
Writes outputs/manifests/arr_c{G}_{stage}.csv and prints the group table as JSON.
"""
import csv
import json
from pathlib import Path

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
M = ROOT / "outputs" / "manifests"
OLD, NEW = "/proj/multimodal-conversation/users/x_rcald", "/nobackup/proj/disk/naiss2025-22-767/personal/caldasr"
ALL_STATES = "all,comprehension,production"

GROUPS = [
    # id, train run_name, eval-only runs, transfer names (source_weights == train run, tribehri.yaml), shapley output basenames
    ("1", "mar_pooled_b2h", [], ["mar_pooled_b2h_avgsubj", "mar_pooled_loso_ne_hh", "mar_pooled_loso_ne_hr"],
     ["pooled_mar_h_own", "pooled_ne_h_cross", "pooled_ne_r_cross"]),
    ("2", "mar_pooled_b2r", [], ["mar_pooled_b2r_avgsubj"], ["pooled_mar_r_own"]),
    ("3", "ne_pooled_b2h", [], ["ne_pooled_b2h_avgsubj", "ne_pooled_loso_mar_hh", "ne_pooled_loso_mar_hr"],
     ["pooled_ne_h_own", "pooled_mar_h_cross", "pooled_mar_r_cross"]),
    ("4", "ne_pooled_b2r", [], ["ne_pooled_b2r_avgsubj"], ["pooled_ne_r_own"]),
    ("5", "mar_ne_loso", [], ["mar_ne_loso_mar_hh", "mar_ne_loso_mar_hr", "mar_ne_loso_ne_hh", "mar_ne_loso_ne_hr"],
     ["pooled_mar_h_joint", "pooled_mar_r_joint", "pooled_ne_h_joint", "pooled_ne_r_joint"]),
]


def load(name):
    return list(csv.DictReader(open(M / name)))


def fix(row):
    return {k: (v.replace(OLD, NEW) if isinstance(v, str) else v) for k, v in row.items()}


def save(name, rows):
    if not rows:
        return None
    with open(M / name, "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return name


finetune = load("ne_pooled_retrain_manifest.csv")
transfer = load("e0c_transfer_manifest.csv")
shapley = load("shapley_cross_manifest.csv")

table = []
for gid, train, evalonly, transfers, shaps in GROUPS:
    tr = sorted((fix(r) for r in finetune if r.get("run_name") == train), key=lambda r: int(r["fold"]))
    ev = sorted((fix(r) for r in finetune if r.get("run_name") in evalonly), key=lambda r: (r["run_name"], int(r["fold"])))
    tf = sorted((fix(r) for r in transfer if r["name"] in transfers), key=lambda r: (r["name"], int(r["fold"])))
    sh = []
    for r in shapley:
        if r["output_dir"].rstrip("/").split("/")[-1] in shaps:
            r = fix(r)
            if r["checkpoint_dir"]:  # held-out-runs arms: all three states (as in block a)
                r["eval_state"] = ALL_STATES
            sh.append(r)
    sh.sort(key=lambda r: (r["output_dir"], int(r["fold"])))
    assert len(tr) == 5, (gid, train, len(tr))
    assert len(ev) == 5 * len(evalonly), (gid, evalonly, len(ev))
    assert len(tf) == 5 * len(transfers), (gid, transfers, len(tf))
    assert len(sh) == 5 * len(shaps), (gid, shaps, len(sh))
    for r in tr + ev:
        # empty output_dir = tribe_finetune.py default "outputs/tribe_finetune", resolved against the
        # config's project root (TribeHRI/); written out so the delete step gets an absolute path
        r["output_dir"] = r["output_dir"] or str(ROOT / "outputs" / "tribe_finetune")
        assert r["output_dir"] == str(ROOT / "outputs" / "tribe_finetune"), r["output_dir"]
        assert NEW in r["config"] and OLD not in json.dumps(r), r
    table.append({
        "group": gid, "train_run": train, "evalonly_runs": evalonly,
        "train": save(f"arr_c{gid}_train.csv", tr), "n_train": len(tr),
        "evalonly": save(f"arr_c{gid}_evalonly.csv", ev), "n_evalonly": len(ev),
        "transfer": save(f"arr_c{gid}_transfer.csv", tf), "n_transfer": len(tf),
        "shapley": save(f"arr_c{gid}_shapley.csv", sh), "n_shapley": len(sh),
        "shapley_states": sorted({r["eval_state"] for r in sh}),
    })
print(json.dumps(table, indent=1))
