#!/usr/bin/env python
"""Experiment 4 -- the Experiment 3 pooled models, brain-wide. Held-out participants.

Experiment 3 asked *how much* a second corpus buys, as one number per participant per cell.
This asks *where* it lands, and pairs that with the channel decomposition already computed by
code/shapley_contrast.py. Same models, same held-out runs, same regime -- only the granularity
changes, so nothing here needs a GPU or a re-fit.

Where the numbers come from, and why this needs no new eval
-----------------------------------------------------------
The transfer eval path writes only metrics.csv and run_summary.json -- no per-vertex maps --
which is why code/deficit_maps.py (which reads outputs/tribe_finetune/*/vertex_maps.npz) can
only build held-out-RUN maps and there has never been a held-out-participant accuracy map.

But the Shapley pass already computed one as a byproduct. Each
`<arm>/fold-N/shapley_by_subject.npz` stores `coalition_values` of shape
(n_subjects, 16 coalitions, 20484 vertices) -- every coalition's vertexwise correlation, per
participant. Two of those sixteen are what we need:

    index 15  'audio_operator,audio_participant,text,video'   the full model
    index  0  ''                                              the empty coalition

so the full-model accuracy map AND the stimulus-independent floor map are both on disk, per
participant, for every arm in the Experiment 3 grid.

Two readouts, and the second is the one that travels
----------------------------------------------------
    raw      z(full_joint) - z(full_own)
    floored  [z(full) - z(empty)]_joint - [z(full) - z(empty)]_own

Section sec:floor of the draft forbids comparing accuracy levels across corpora on raw r,
because Marseille's block schedule contributes 61-67% of a held-out-participant cell and
NeuroEngage's contributes ~1%. Every contrast here is WITHIN a column, so the floor is common
to both rows and cancels in the raw view too -- but the floored view is what any statement
comparing Marseille's map to NeuroEngage's has to be made on, and it costs nothing to compute
since v(empty) is right there beside v(full).

Pairing
-------
Under leave-one-participant-out each participant is tested in exactly one fold, so
concatenating the five folds gives the cohort once. The own-corpus and joint arms of a column
share an eval_dataset and therefore a split, so they see the same participants in the same
folds; the script asserts this rather than trusting it.

Outputs -> outputs/exp4_maps/
    <column>_{raw,floored}.npz   per_subject / mean_value / t / p / q / significant / tested
    exp4_networks.csv            Yeo-17 network summary, one row per column x readout x network
    exp4_summary.csv             whole-cortex summary, one row per column x readout
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, "/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2")
from dialog2brain.vertex_stats import vertex_group_ttest  # noqa: E402

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
INTERP = ROOT / "outputs" / "interpretability"
OUT = ROOT / "outputs" / "exp4_maps"
YEO = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/brainai/paper_pipeline/outputs/"
           "11_build_yeo17_mapping/yeo17_fsaverage5.npy")

FULL, EMPTY = 15, 0
FULL_NAME = "audio_operator,audio_participant,text,video"

YEO17 = {
    1: "Visual central", 2: "Visual peripheral", 3: "Somatomotor A", 4: "Somatomotor B",
    5: "Dorsal attention A", 6: "Dorsal attention B", 7: "Salience/VenAttn A",
    8: "Salience/VenAttn B", 9: "Limbic A", 10: "Limbic B", 11: "Control C",
    12: "Control A", 13: "Control B", 14: "Temporal parietal", 15: "Default C",
    16: "Default A", 17: "Default B",
}

# column -> (own-corpus arm, joint arm). Directory names under outputs/interpretability.
COLUMNS = {
    "MAR human": ("pooled_mar_h_own", "pooled_mar_h_joint"),
    "MAR robot": ("pooled_mar_r_own", "pooled_mar_r_joint"),
    "NE human":  ("pooled_ne_h_own",  "pooled_ne_h_joint"),
    "NE robot":  ("pooled_ne_r_own",  "pooled_ne_r_joint"),
}

Z_CLIP = 0.999999


def _z(r: np.ndarray) -> np.ndarray:
    return np.arctanh(np.clip(r, -Z_CLIP, Z_CLIP))


def load_arm(cell: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """-> (subjects, full[n_subjects, n_vertices], empty[n_subjects, n_vertices]) in Fisher-z.

    Each output_dir holds exactly one condition subdirectory (named after the
    transfer_condition for these arms), so resolve it rather than assume the name.
    """
    root = INTERP / cell / "shapley_modality"
    candidates = sorted(d for d in root.glob("*") if d.is_dir())
    if len(candidates) != 1:
        raise SystemExit(f"cannot resolve condition dir under {root}: {[d.name for d in candidates]}")
    files = sorted(candidates[0].glob("fold-*/shapley_by_subject.npz"))
    if not files:
        raise SystemExit(f"no shapley_by_subject.npz under {candidates[0]}")

    subjects: list[str] = []
    full: list[np.ndarray] = []
    empty: list[np.ndarray] = []
    for path in files:
        d = np.load(path, allow_pickle=True)
        coalitions = [str(c) for c in d["coalitions"]]
        # Guard the two hardcoded indices: a change to coalition ordering upstream would
        # otherwise silently swap the full model for a singleton, which is exactly the class
        # of error that looks like a result.
        if coalitions[FULL] != FULL_NAME or coalitions[EMPTY] != "":
            raise SystemExit(
                f"coalition order changed in {path}: [{EMPTY}]={coalitions[EMPTY]!r} "
                f"[{FULL}]={coalitions[FULL]!r}, expected '' and {FULL_NAME!r}"
            )
        cv = d["coalition_values"]
        subjects.extend(str(s) for s in d["subjects"])
        full.append(_z(cv[:, FULL, :].astype(np.float64)))
        empty.append(_z(cv[:, EMPTY, :].astype(np.float64)))

    if len(set(subjects)) != len(subjects):
        dupes = sorted({s for s in subjects if subjects.count(s) > 1})
        raise SystemExit(f"{cell}: participant appears in more than one fold: {dupes}")
    return subjects, np.concatenate(full), np.concatenate(empty)


def network_rows(column: str, readout: str, values: np.ndarray, tested: np.ndarray,
                 yeo: np.ndarray) -> list[dict]:
    rows = []
    for net in range(1, 18):
        mask = tested & (yeo == net) & np.isfinite(values).all(0)
        if mask.sum() < 50:
            continue
        per_subject = values[:, mask].mean(axis=1)
        t, p = stats.ttest_1samp(per_subject, 0.0)
        rows.append({
            "column": column, "readout": readout, "network_id": net, "network": YEO17[net],
            "n_vertices": int(mask.sum()), "n_subjects": values.shape[0],
            "mean_dz": per_subject.mean(), "sem_dz": per_subject.std(ddof=1) / np.sqrt(len(per_subject)),
            "d_z": per_subject.mean() / per_subject.std(ddof=1),
            "t": t, "p": p, "n_positive": int((per_subject > 0).sum()),
        })
    # Holm across the 17 networks of this column x readout, matching yeo_contrasts.py
    order = np.argsort([r["p"] for r in rows])
    m = len(rows)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, rows[i]["p"] * (m - rank)))
        rows[i]["p_holm"] = running
        rows[i]["sig"] = running < 0.05
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    yeo = np.load(YEO)
    net_rows: list[dict] = []
    summary: list[dict] = []

    for column, (own_cell, joint_cell) in COLUMNS.items():
        own_s, own_full, own_empty = load_arm(own_cell)
        joint_s, joint_full, joint_empty = load_arm(joint_cell)
        if own_s != joint_s:
            raise SystemExit(
                f"{column}: the two rows do not share participants in fold order -- "
                f"own={own_s[:4]}... joint={joint_s[:4]}... (n={len(own_s)}/{len(joint_s)})"
            )

        readouts = {
            "raw": joint_full - own_full,
            "floored": (joint_full - joint_empty) - (own_full - own_empty),
        }
        for readout, values in readouts.items():
            # Signed differences already in Fisher-z, and the joint model could lose as
            # easily as win, so: correlations=False, two-sided.
            res = vertex_group_ttest(values, correlations=False, alternative="two-sided")
            tested = np.asarray(res.tested)
            sig = np.asarray(res.significant)
            np.savez_compressed(
                OUT / f"{column.replace(' ', '_')}_{readout}.npz",
                per_subject=values.astype(np.float32), subjects=np.array(own_s),
                mean_value=np.asarray(res.mean_value, dtype=np.float32),
                t=np.asarray(res.t, dtype=np.float32), q=np.asarray(res.q, dtype=np.float32),
                tested=tested, significant=sig,
            )
            per_subject_cortex = values[:, tested].mean(axis=1)
            t, p = stats.ttest_1samp(per_subject_cortex, 0.0)
            summary.append({
                "column": column, "readout": readout, "n_subjects": values.shape[0],
                "n_tested_vertices": int(tested.sum()),
                "pct_cortex_sig": 100.0 * sig.sum() / max(int(tested.sum()), 1),
                "mean_dz": per_subject_cortex.mean(),
                "sem_dz": per_subject_cortex.std(ddof=1) / np.sqrt(len(per_subject_cortex)),
                "d_z": per_subject_cortex.mean() / per_subject_cortex.std(ddof=1),
                "t": t, "p": p, "n_positive": int((per_subject_cortex > 0).sum()),
            })
            net_rows.extend(network_rows(column, readout, values, tested, yeo))
            print(f"{column:<10} {readout:<8} n={values.shape[0]:>3}  "
                  f"mean dz {per_subject_cortex.mean():+.4f}  "
                  f"{100.0 * sig.sum() / max(int(tested.sum()), 1):5.1f}% of cortex  p={p:.4f}")

    with open(OUT / "exp4_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(OUT / "exp4_networks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(net_rows[0].keys()))
        w.writeheader()
        w.writerows(net_rows)
    print(f"\nwrote {OUT}/exp4_summary.csv ({len(summary)} rows) and "
          f"exp4_networks.csv ({len(net_rows)} rows)")


if __name__ == "__main__":
    main()
