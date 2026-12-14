#!/usr/bin/env python
"""Contrast per-subject modality Shapley maps between two arms.

Combining across folds must Fisher-average the COALITION values and take Shapley last:
Shapley is a linear combination of coalition values, but the Fisher mean is not linear, so
taking Shapley per fold and averaging afterwards is a different estimator. The per-fold files
therefore store `coalition_values` alongside `shapley`, and this script uses the former.

Per subject and modality the contrast is a difference of two Fisher-z'd correlations, i.e. a
signed quantity -- so vertex_group_ttest is called with correlations=False, two-sided, exactly
as for the accuracy deficit maps.
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dialog2brain.vertex_stats import vertex_group_ttest  # noqa: E402
from deficit_maps import YEO17  # noqa: E402

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
INTERP = ROOT / "outputs" / "interpretability"
YEO = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/brainai/paper_pipeline/outputs/"
           "11_build_yeo17_mapping/yeo17_fsaverage5.npy")
_CLIP = 0.999999
CONDITION = "full_train_dual_audio_linear_fusion"


def _shapley_weights(modalities: list[str]) -> dict[str, dict[str, float]]:
    """Weight on each coalition key, per modality, for the exact Shapley value."""
    n = len(modalities)
    out: dict[str, dict[str, float]] = {}
    for modality in modalities:
        others = [m for m in modalities if m != modality]
        w: dict[str, float] = {}
        for size in range(len(others) + 1):
            for subset in itertools.combinations(others, size):
                weight = math.factorial(len(subset)) * math.factorial(n - len(subset) - 1) / math.factorial(n)
                with_key = ",".join(sorted((*subset, modality)))
                without_key = ",".join(sorted(subset))
                w[with_key] = w.get(with_key, 0.0) + weight
                w[without_key] = w.get(without_key, 0.0) - weight
        out[modality] = w
    return out


def load_cell(cell: str, state: str | None = None) -> tuple[list[str], list[str], np.ndarray]:
    """-> (subjects, modalities, shapley[n_subjects, n_modalities, n_vertices])

    `state` selects a state-restricted run (``state-comprehension`` / ``state-production``);
    None reads the all-timepoint output.
    """
    # LORO arms sit under CONDITION; the LOSO arms (added 2026-09-11) are addressed by
    # transfer_condition, so run_shapley_modality names their subdirectory after that
    # instead. Each output_dir holds exactly one, so resolve it rather than assume.
    root = INTERP / cell / "shapley_modality"
    candidates = sorted(d for d in root.glob("*") if d.is_dir())
    if (root / CONDITION).is_dir():
        base = root / CONDITION
    elif len(candidates) == 1:
        base = candidates[0]
    else:
        raise SystemExit(f"cannot resolve condition dir under {root}: {[d.name for d in candidates]}")
    if state:
        base = base / f"state-{state}"
    files = sorted(base.glob("fold-*/shapley_by_subject.npz"))
    if not files:
        raise SystemExit(f"no shapley_by_subject.npz under {INTERP / cell}")
    per_fold: dict[str, list[np.ndarray]] = {}
    coalitions = modalities = None
    for path in files:
        d = np.load(path, allow_pickle=True)
        coalitions = [str(c) for c in d["coalitions"]]
        modalities = [str(m) for m in d["modalities"]]
        model_mods = [str(m) for m in d["model_modalities"]]
        for subject, row in zip([str(s) for s in d["subjects"]], d["coalition_values"]):
            per_fold.setdefault(subject, []).append(row)          # (n_coalitions, n_vertices)

    subjects = sorted(per_fold)
    # Fisher-mean the coalition values across folds, per subject, THEN take Shapley.
    stacked = []
    for subject in subjects:
        z = np.arctanh(np.clip(np.stack(per_fold[subject]), -_CLIP, _CLIP))
        with np.errstate(invalid="ignore"):
            stacked.append(np.tanh(np.nanmean(z, axis=0)))
    values = np.stack(stacked)                                    # (n_subj, n_coalitions, n_vert)

    weights = _shapley_weights(model_mods)
    index = {key: i for i, key in enumerate(coalitions)}
    shapley = np.stack([
        sum(w * values[:, index[key], :] for key, w in weights[m].items())
        for m in model_mods
    ], axis=1)                                                    # (n_subj, n_mod, n_vert)
    return subjects, modalities, shapley.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, help="cell scored FIRST (positive Δ favours this one)")
    ap.add_argument("--b", required=True)
    ap.add_argument("--state", default=None, choices=[None,"comprehension","production"])
    ap.add_argument("--mask-min-r", type=float, default=0.0,
                    help="restrict the network breakdown to vertices whose mean full-model r exceeds this")
    args = ap.parse_args()

    subj_a, mods, sh_a = load_cell(args.a, args.state)
    subj_b, mods_b, sh_b = load_cell(args.b, args.state)
    assert mods == mods_b, f"modality order differs: {mods} vs {mods_b}"
    keys = sorted(set(subj_a) & set(subj_b))
    ia = [subj_a.index(k) for k in keys]
    ib = [subj_b.index(k) for k in keys]
    A, B = sh_a[ia], sh_b[ib]
    yeo = np.load(YEO)

    print(f"{args.a}  vs  {args.b}   [{args.state or 'all timepoints'}]   n={len(keys)} paired subjects\n")
    print(f"{'modality':22s} {args.a[:12]:>12s} {args.b[:12]:>12s} {'Δ':>10s} {'% cortex sig':>13s}")
    total_a, total_b = np.nansum(A, axis=1), np.nansum(B, axis=1)
    for i, mod in enumerate(mods):
        d = A[:, i, :] - B[:, i, :]
        res = vertex_group_ttest(d, correlations=False, alternative="two-sided")
        frac = res.significant.sum() / max(res.tested.sum(), 1)
        print(f"{mod:22s} {np.nanmean(A[:,i,:]):12.5f} {np.nanmean(B[:,i,:]):12.5f} "
              f"{np.nanmean(d):+10.5f} {frac:13.1%}")
        np.savez_compressed(
            ROOT / "outputs" / "deficit_maps" / f"shapley_{args.a}_vs_{args.b}_{args.state or 'all'}_{mod}.npz",
            mean_value=res.mean_value, t=res.t, q=res.q,
            significant=res.significant, tested=res.tested,
            per_subject=d.astype(np.float32), subjects=np.array(keys))
        if res.significant.sum() > 30:
            rows = []
            for n in range(1, 18):
                m = res.tested & (yeo == n)
                if m.sum() < 50:
                    continue
                rows.append(((res.significant & m).sum() / m.sum(), np.nanmedian(res.mean_value[m]), YEO17.get(n, str(n))))
            rows.sort(reverse=True)
            for f, v, name in rows[:3]:
                print(f"    {name:24s} {f:6.1%} of network   median Δ {v:+.5f}")

    print(f"\ntotal Shapley (sum over modalities): {np.nanmean(total_a):.5f} vs {np.nanmean(total_b):.5f}")
    print(f"maps written to {ROOT / 'outputs' / 'deficit_maps'}")


if __name__ == "__main__":
    main()
