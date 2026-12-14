#!/usr/bin/env python3
"""Build Arrhenius manifests for block b (held-out participants + NeuroEngage held-out runs).

One group per trained source model; each group = train -> evals -> Shapley -> delete checkpoints,
so at most one source model's 5 checkpoints (~25 GB) are on disk at a time.
Rows are taken from the last Berzelius manifests (which list every arm) and path-rewritten.
Writes outputs/manifests/arr_b{G}_{stage}.csv and prints the group table as JSON.
"""
import csv
import json
from pathlib import Path

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
M = ROOT / "outputs" / "manifests"
OLD, NEW = "/proj/multimodal-conversation/users/x_rcald", "/nobackup/proj/disk/naiss2025-22-767/personal/caldasr"
ALL_STATES = "all,comprehension,production"

GROUPS = [
    # id, train run_name, train rows also needing --eval-only (shared checkpoint), transfer names, shapley output basenames
    ("1", "s1src_marseille_human_primary", [], ["mar_hh_loso_avgsubj", "s1mar_zeroshot_marseille_robot"], ["loso_mar_h2h", "loso_mar_h2r"]),
    ("2", "s2_hronly_marseille_robot", [], ["s2_mar_robot_avgsubj", "s2mar_rev_zeroshot_mar_hh"], ["loso_mar_r2r", "loso_mar_r2h"]),
    ("3", "ne_hh_loso", [], ["ne_hh_loso_avgsubj", "ne_hh_loso_zeroshot_ne_robot"], ["loso_ne_h2h", "loso_ne_h2r"]),
    ("4", "s2_hronly_neuroengage_robot", [], ["s2_ne_robot_avgsubj", "s2rev_zeroshot_dialog2brain"], ["loso_ne_r2r", "loso_ne_r2h"]),
    ("5", "ne_loro_h2h", [], [], ["ne_h2h"]),
    ("6", "ne_loro_r2r", [], [], ["ne_r2r"]),
    ("7", "ne_loro_b2h", ["ne_loro_b2r"], [], ["ne_b2h", "ne_b2r"]),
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


finetune = load("e0c_retrain_manifest.csv")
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
        "train": save(f"arr_b{gid}_train.csv", tr), "n_train": len(tr),
        "evalonly": save(f"arr_b{gid}_evalonly.csv", ev), "n_evalonly": len(ev),
        "transfer": save(f"arr_b{gid}_transfer.csv", tf), "n_transfer": len(tf),
        "shapley": save(f"arr_b{gid}_shapley.csv", sh), "n_shapley": len(sh),
        "shapley_states": sorted({r["eval_state"] for r in sh}),
    })
print(json.dumps(table, indent=1))
