#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one dialog2brain manifest row.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--row", type=int, default=None)
    parser.add_argument("--eval-only", action="store_true", help="Rescore existing checkpoints instead of (re)training; only applies to tribe_finetune/transfer rows.")
    args = parser.parse_args()
    row_index = args.row if args.row is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if row_index < 0 or row_index >= len(rows):
        raise IndexError(f"Manifest row {row_index} outside 0..{len(rows) - 1}")
    row = rows[row_index]
    config = row.get("config", "configs/paper.yaml") or "configs/paper.yaml"
    if row["family"] == "linear_ridge":
        command = [
            sys.executable,
            "-m",
            "dialog2brain.linear_ridge",
            "--condition",
            row["condition"],
            "--fold",
            row["fold"],
            "--dataset",
            row.get("train_dataset") or "dialog2brain",
            "--config",
            config,
        ]
        if row.get("output_dir"):
            command += [f"--output-dir={row['output_dir']}"]
        if row.get("method"):
            command += [f"--method={row['method']}"]
        if row.get("delays"):
            command += [f"--delays={row['delays']}"]
        if row.get("train_state"):
            command += [f"--train-state={row['train_state']}"]
        if row.get("backend"):
            command += [f"--backend={row['backend']}"]
        if row.get("n_iter"):
            command += [f"--n-iter={row['n_iter']}"]
        if row.get("two_stage"):
            command += [f"--two-stage={row['two_stage']}"]
        if row.get("single_group"):
            command += [f"--single-group={row['single_group']}"]
    elif row["family"] == "tribe_finetune":
        command = [
            sys.executable,
            "-m",
            "dialog2brain.tribe_finetune",
            "--condition",
            row["condition"],
            "--fold",
            row["fold"],
            "--dataset",
            row.get("train_dataset") or "dialog2brain",
            "--config",
            config,
        ]
        if row.get("output_dir"):
            command += [f"--output-dir={row['output_dir']}"]
        if row.get("run_name"):
            command += ["--run-name", row["run_name"]]
        if args.eval_only:
            command += ["--eval-only"]
        for override in filter(None, (row.get("set") or "").split(";")):
            command += ["--set", override]
    elif row["family"] == "transfer":
        command = [
            sys.executable,
            "-m",
            "dialog2brain.transfer",
            "--condition",
            row["condition"],
            "--fold",
            row["fold"],
            "--config",
            config,
        ]
        if row.get("output_dir"):
            command += [f"--output-dir={row['output_dir']}"]
        if args.eval_only:
            command += ["--eval-only"]
        for override in filter(None, (row.get("set") or "").split(";")):
            command += ["--set", override]
    elif row["family"] == "tribe_explainability":
        command = [
            sys.executable,
            "-m",
            "dialog2brain.explainability",
            "--method",
            row["method"],
            "--condition",
            row["condition"],
            "--fold",
            row["fold"],
            "--dataset",
            row.get("eval_dataset") or "dialog2brain",
            "--config",
            config,
        ]
        if row.get("transfer_condition"):
            command += ["--transfer-condition", row["transfer_condition"]]
        if row.get("output_dir"):
            command += [f"--output-dir={row['output_dir']}"]
        if row.get("eval_state"):
            command += ["--eval-state", row["eval_state"]]
        if row.get("checkpoint_dir"):
            command += ["--checkpoint-dir", row["checkpoint_dir"]]
        for override in filter(None, (row.get("set") or "").split(";")):
            command += ["--set", override]
    else:
        raise ValueError(f"Unsupported row family for this launcher: {row['family']}")
    print("Executing:", " ".join(command), flush=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
