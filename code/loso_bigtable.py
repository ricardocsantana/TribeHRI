#!/usr/bin/env python
"""The LOSO big table: three pooled training sets x four corpus x condition test columns.

    row 1  Marseille pooled     -- both MAR conditions, MAR subjects only
    row 2  NeuroEngage pooled   -- both NE conditions, NE subjects only
    row 3  both corpora pooled  -- all four groups

Every cell is leave-one-SUBJECT-out and is read through the model's trained GENERIC readout
row (`subject_head: average`), because a held-out subject's own row never receives gradient
and scoring through it costs 5-19%.

WHAT IS AND IS NOT COMPARABLE HERE. Within a column, all three rows are scored on the same
held-out runs fold-for-fold -- the columns are defined by marseille_pooled_b2h/b2r and
neuroengage_pooled_b2h/b2r, and every row's cell is an evaluation against those same split
files -- so row-to-row differences are paired within subject and are the table's content.
ACROSS columns nothing is comparable: the cross-corpus diagnosis shows Marseille's columns carry
a block-onset floor worth 61-67% of a LOSO cell that NeuroEngage's columns do not have, so a
Marseille cell and a NeuroEngage cell are not on one scale.

    python code/loso_bigtable.py [--prefix bigtable]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
sys.path.insert(0, str(ROOT / "code"))
_spec = importlib.util.spec_from_file_location("paper_stats", ROOT / "code" / "paper_stats.py")
_ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ps)
z, tost, boot_ci = _ps.z, _ps.tost, _ps.boot_ci
MARGIN, SEED = _ps.MARGIN, _ps.SEED

# column -> the eval dataset that defines its held-out runs
COLUMNS = {
    "MAR human": "marseille_pooled_b2h",
    "MAR robot": "marseille_pooled_b2r",
    "NE human": "neuroengage_pooled_b2h",
    "NE robot": "neuroengage_pooled_b2r",
}
# row -> column -> transfer condition name
ROWS = {
    "Marseille pooled": {
        "MAR human": "mar_pooled_b2h_avgsubj", "MAR robot": "mar_pooled_b2r_avgsubj",
        "NE human": "mar_pooled_loso_ne_hh", "NE robot": "mar_pooled_loso_ne_hr",
    },
    "NeuroEngage pooled": {
        "MAR human": "ne_pooled_loso_mar_hh", "MAR robot": "ne_pooled_loso_mar_hr",
        "NE human": "ne_pooled_b2h_avgsubj", "NE robot": "ne_pooled_b2r_avgsubj",
    },
    "Both corpora pooled": {
        "MAR human": "mar_ne_loso_mar_hh", "MAR robot": "mar_ne_loso_mar_hr",
        "NE human": "mar_ne_loso_ne_hh", "NE robot": "mar_ne_loso_ne_hr",
    },
}
# which single-corpus row is "own corpus" for each column
OWN = {"MAR human": "Marseille pooled", "MAR robot": "Marseille pooled",
       "NE human": "NeuroEngage pooled", "NE robot": "NeuroEngage pooled"}
OTHER = {"MAR human": "NeuroEngage pooled", "MAR robot": "NeuroEngage pooled",
         "NE human": "Marseille pooled", "NE robot": "Marseille pooled"}


def paired(left: pd.Series, right: pd.Series, rng) -> dict:
    """Paired contrast on Fisher-z, subject as the unit, with a TOST at the paper margin."""
    shared = sorted(set(left.index) & set(right.index))
    a, b = z(left.loc[shared].to_numpy()), z(right.loc[shared].to_numpy())
    d = a - b
    t, p = stats.ttest_rel(a, b)
    lo, hi = boot_ci(d, 0.95, rng)
    p_tost, equivalent = tost(d, MARGIN)
    return {
        "n": len(shared), "delta_z": float(d.mean()), "ci_lo": lo, "ci_hi": hi,
        "t": float(t), "p": float(p),
        "d_z": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) else float("nan"),
        "better": int((d > 0).sum()),
        "pct": float(100 * (np.tanh(a.mean()) - np.tanh(b.mean())) / np.tanh(b.mean())),
        "p_tost": p_tost, "equivalent_at_margin": bool(equivalent),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="bigtable")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    cells, missing = {}, []
    for row, cols in ROWS.items():
        for col, condition in cols.items():
            try:
                cells[(row, col)] = _ps.load(args.prefix, COLUMNS[col], condition)
            except SystemExit:
                missing.append(f"{row} / {col} ({condition})")
    if missing:
        print("MISSING CELLS -- table is incomplete:")
        for m in missing:
            print(f"  {m}")
        print()

    print("=" * 96)
    print("LOSO BIG TABLE -- subject-level mean vertexwise correlation +/- SEM (n subjects)")
    print("rows = pooled training set, columns = test corpus x condition")
    print("=" * 96)
    head = f"{'trained on':22s}" + "".join(f"{c:>18s}" for c in COLUMNS)
    print(head)
    for row in ROWS:
        line = f"{row:22s}"
        for col in COLUMNS:
            s = cells.get((row, col))
            if s is None:
                line += f"{'--':>18s}"
            else:
                # Project convention: cells are the plain subject-level
                # mean +/- SEM of r. Contrasts below are on Fisher-z, also by convention.
                v = s.to_numpy()
                m = v.mean(); sem = v.std(ddof=1) / np.sqrt(len(v))
                line += f"{m:>11.4f}+-{sem:.3f}"
        print(line)
    counts = []
    for col in COLUMNS:
        sizes = {len(cells[(row, col)]) for row in ROWS if (row, col) in cells}
        counts.append("/".join(str(n) for n in sorted(sizes)) if sizes else "--")
    print(f"{'n subjects':22s}" + "".join(f"{c:>18s}" for c in counts))

    print()
    print("=" * 96)
    print("WITHIN-COLUMN CONTRASTS (paired on subjects, Fisher-z; margin = %.2f)" % MARGIN)
    print("=" * 96)
    out = []
    for col in COLUMNS:
        for label, a, b in (
            ("joint - own corpus", "Both corpora pooled", OWN[col]),
            ("joint - other corpus", "Both corpora pooled", OTHER[col]),
            ("own - other corpus", OWN[col], OTHER[col]),
        ):
            if (a, col) not in cells or (b, col) not in cells:
                continue
            r = paired(cells[(a, col)], cells[(b, col)], rng)
            r.update(column=col, contrast=label, left=a, right=b)
            out.append(r)
            eq = " EQUIVALENT" if r["equivalent_at_margin"] else ""
            print(f"{col:11s} {label:22s} dz={r['delta_z']:+.4f} "
                  f"[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] {r['pct']:+6.1f}% "
                  f"t={r['t']:+5.2f} p={r['p']:.4f} d_z={r['d_z']:+.2f} "
                  f"{r['better']}/{r['n']}{eq}")
        print()

    dest = ROOT / "outputs" / "paper_stats" / "loso_bigtable.csv"
    pd.DataFrame(out).to_csv(dest, index=False)
    grid = [{"row": r, "column": c,
             "mean_r": float(s.to_numpy().mean()),
             "sem_r": float(s.to_numpy().std(ddof=1) / np.sqrt(len(s))),
             "n_subjects": len(s)}
            for (r, c), s in cells.items()]
    pd.DataFrame(grid).to_csv(ROOT / "outputs" / "paper_stats" / "loso_bigtable_cells.csv", index=False)
    print(f"wrote {dest} and loso_bigtable_cells.csv")


if __name__ == "__main__":
    main()
