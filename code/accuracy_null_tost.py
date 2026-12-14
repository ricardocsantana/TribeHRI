"""Was "nothing in auditory cortex" ever established, or only unresolved?

Split out of `response_contrast.py`, where it crashed: the NeuroEngage condition map is unpaired
and stores `mean_h2h`/`mean_r2r` rather than a `per_subject` difference, so only the paired
Marseille map can carry a within-participant equivalence test. Maps without `per_subject` are
skipped rather than faked.

This is the accuracy-side companion to `response_contrast.py`'s measured-response test: the same
vertices, the same participants, the same networks, asking whether the *accuracy* contrast's
per-network nulls are established at the paper's 0.02 Fisher-z margin.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr")
MAPS = ROOT / "TribeHRI" / "outputs" / "deficit_maps"
YEO = ROOT / "brainai/paper_pipeline/outputs/11_build_yeo17_mapping/yeo17_fsaverage5.npy"
OUT = Path("outputs/response_contrast")
MARGIN = 0.02
YEO17 = {1: "Visual central", 2: "Visual peripheral", 3: "Somatomotor A", 4: "Somatomotor B",
         5: "Dorsal attention A", 6: "Dorsal attention B", 7: "Salience/VenAttn A",
         8: "Salience/VenAttn B", 9: "Limbic A", 10: "Limbic B", 11: "Control C",
         12: "Control A", 13: "Control B", 14: "Temporal parietal", 15: "Default C",
         16: "Default A", 17: "Default B"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    networks = np.load(YEO)
    rows = []
    for name, label in (("simple_POOLED_model_(saw_both)", "cond_pooled"),
                        ("human_deficit", "deficit_human"),
                        ("robot_deficit", "deficit_robot")):
        path = MAPS / f"{name}.npz"
        data = np.load(path, allow_pickle=True)
        if "per_subject" not in data:
            print(f"  {label}: no per_subject array (unpaired map) -- skipped")
            continue
        values = data["per_subject"]
        tested = data["tested"] if "tested" in data else np.isfinite(values).all(0)
        for net in range(1, 18):
            mask = tested & (networks == net) & np.isfinite(values).all(0)
            if mask.sum() < 50:
                continue
            per_subject = values[:, mask].mean(axis=1)
            n = len(per_subject)
            se = per_subject.std(ddof=1) / np.sqrt(n)
            t = stats.ttest_1samp(per_subject, 0.0)
            p_tost = float(max(stats.t.sf((per_subject.mean() + MARGIN) / se, n - 1),
                               stats.t.cdf((per_subject.mean() - MARGIN) / se, n - 1)))
            rows.append({"map": label, "network_id": net, "network": YEO17[net],
                         "n_subjects": n, "delta_z": float(per_subject.mean()),
                         "p": float(t.pvalue), "p_tost": p_tost,
                         "min_equivalence_margin": float(
                             abs(per_subject.mean()) + stats.t.ppf(0.95, n - 1) * se)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "accuracy_null_tost.csv", index=False)
    for label in table["map"].unique():
        block = table[table["map"] == label]
        print(f"\n{label}: {int((block.p_tost < 0.05).sum())}/{len(block)} networks equivalent "
              f"at {MARGIN}; {int((block.p < 0.05).sum())}/{len(block)} non-zero at p<.05")
        for _, r in block.sort_values("min_equivalence_margin").iterrows():
            verdict = "EQUIV" if r.p_tost < 0.05 else "     "
            print(f"  {r.network:24s} dz={r.delta_z:+.4f} p={r.p:7.4f} "
                  f"min margin={r.min_equivalence_margin:.4f} {verdict}")


if __name__ == "__main__":
    main()
