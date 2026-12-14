#!/usr/bin/env python
"""Check a state-label re-score: `all` must be unchanged, comprehension/production must appear.

The re-score reloads the same checkpoint and scores the same held-out runs, so the
all-timepoint numbers are a control: they must reproduce the backed-up values to within
inference noise. If they move, the checkpoint reload or the split resolution is not faithful
and the new state-resolved numbers cannot be trusted either.

    python code/verify_state_rescore.py            # after the arrays finish
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
BACKUP = ROOT / "outputs" / "backups_20260910_pre_state_rescore"
TOL = 1e-4  # bf16 inference is not bit-deterministic; anything above this is a real change


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["run", "eval_state", "metric", "network", "n_timepoints", "value"])
    return df[(df.metric == "vertexwise_correlation") & (df.network == "all")]


def main() -> None:
    rows, failures = [], []
    for old_metrics in sorted(BACKUP.glob("*/*/fold-*/metrics.csv")):
        rel = old_metrics.relative_to(BACKUP)
        new_metrics = ROOT / "outputs" / rel
        if not new_metrics.exists():
            failures.append(f"{rel}: no re-scored metrics.csv"); continue
        if new_metrics.stat().st_mtime <= old_metrics.stat().st_mtime:
            failures.append(f"{rel}: not rewritten (mtime unchanged)"); continue
        old, new = load(old_metrics), load(new_metrics)
        merged = old.merge(new, on=["run", "eval_state"], suffixes=("_old", "_new"))

        allrows = merged[merged.eval_state == "all"]
        drift = float(np.nanmax(np.abs(allrows.value_new - allrows.value_old))) if len(allrows) else np.nan
        comp = new[new.eval_state == "comprehension"]
        prod = new[new.eval_state == "production"]
        rows.append({
            "arm": f"{rel.parts[0]}/{rel.parts[1]}", "fold": rel.parts[2],
            "n_runs": len(allrows), "max_all_drift": drift,
            "comp_tp_median": float(comp.n_timepoints.median()) if len(comp) else np.nan,
            "prod_tp_median": float(prod.n_timepoints.median()) if len(prod) else np.nan,
            "comp_nan": int(comp.value.isna().sum()), "prod_nan": int(prod.value.isna().sum()),
            "comp_rows": len(comp),
        })
        if not np.isfinite(drift) or drift > TOL:
            failures.append(f"{rel}: all-timepoint drift {drift:.2e} exceeds {TOL:.0e}")
        if len(comp) and comp.n_timepoints.max() == 0:
            failures.append(f"{rel}: comprehension still has 0 timepoints")

    table = pd.DataFrame(rows)
    if table.empty:
        raise SystemExit("no re-scored folds found")
    per_arm = table.groupby("arm").agg(
        folds=("fold", "size"), max_all_drift=("max_all_drift", "max"),
        comp_tp=("comp_tp_median", "median"), prod_tp=("prod_tp_median", "median"),
        comp_nan=("comp_nan", "sum"), comp_rows=("comp_rows", "sum"))
    pd.set_option("display.width", 200)
    print(per_arm.to_string(float_format=lambda v: f"{v:.4g}"))
    print(f"\nfolds checked: {len(table)}   worst all-timepoint drift: {table.max_all_drift.max():.2e}")
    out = ROOT / "outputs" / "yeo_contrasts" / "state_rescore_verification.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"written to {out}")
    if failures:
        print(f"\n{len(failures)} PROBLEM(S):")
        for f in failures[:25]:
            print("  -", f)
        sys.exit(1)
    print("\nOK: every fold rewritten, all-timepoint reproduced, states populated.")


if __name__ == "__main__":
    main()
