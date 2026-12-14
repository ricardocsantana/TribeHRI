#!/usr/bin/env python
"""Vertexwise maps of the mismatched-training deficit, and its human/robot interaction.

Answers the question the accuracy grids cannot: *where* in cortex does a robot-trained model
fail to predict human conversation, and is that the same cortex where the (smaller) reverse
deficit lives? Auditory / superior temporal would favour a speech account of the asymmetry;
temporo-parietal and medial prefrontal a mentalising one.

Inputs are the per-run held-out vertex maps `tribe_finetune.run_condition` already wrote
(`vertex_maps.npz`, `corr__all` of shape (n_runs, n_vertices)). Nothing is retrained and no GPU
is used.

Pipeline, matching the conventions already used for the scalar tables:
  1. Fisher-mean each subject's runs, across folds, to one map per subject
     (arctanh -> nanmean -> tanh, clip 0.999999) -- same as subject_vertex_maps.py.
  2. Contrast per subject in Fisher-z, which is where the difference of two correlations is
     approximately normal.
  3. One-sample t across subjects at every vertex, BH-FDR over tested vertices only
     (vertex_stats.vertex_group_ttest, correlations=False since the input is a signed
     difference, alternative="two-sided").

Four maps:
  human_deficit   h2h - r2h   cost of robot-training when predicting HUMAN conversation
  robot_deficit   r2r - h2r   cost of human-training when predicting ROBOT conversation
  interaction     (h2h-r2h) - (r2r-h2r)   the spatial form of the t(24)=6.52 asymmetry
  ne_condition    NE h2h vs r2r           UNPAIRED (disjoint cohorts) -- Welch, matched-speech control

The NE map is a two-sample test by necessity: NeuroEngage's conditions were run on different
people, so there is no within-subject difference to take. It is reported as a control -- with
speech held constant there, a null map is the expected result and an informative one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, "/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2")
from dialog2brain.vertex_stats import vertex_group_ttest  # noqa: E402

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
FT = ROOT / "outputs" / "tribe_finetune"
OUT = ROOT / "outputs" / "deficit_maps"
YEO = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/brainai/paper_pipeline/outputs/"
           "11_build_yeo17_mapping/yeo17_fsaverage5.npy")
_CLIP = 0.999999

# Yeo 17-network names, in the atlas' own order (1..17).
YEO17 = {
    1: "Visual central", 2: "Visual peripheral", 3: "Somatomotor A", 4: "Somatomotor B",
    5: "Dorsal attention A", 6: "Dorsal attention B", 7: "Salience/VenAttn A",
    8: "Salience/VenAttn B", 9: "Limbic A", 10: "Limbic B", 11: "Control C",
    12: "Control A", 13: "Control B", 14: "Temporal parietal", 15: "Default C",
    16: "Default A", 17: "Default B",
}


def subject_maps(condition: str) -> dict[str, np.ndarray]:
    """Fisher-mean each subject's held-out run maps across all folds -> one map per subject."""
    per_subject: dict[str, list[np.ndarray]] = {}
    files = sorted((FT / condition).glob("fold-*/vertex_maps.npz"))
    if not files:
        raise SystemExit(f"no vertex_maps.npz under {FT / condition}")
    for path in files:
        data = np.load(path, allow_pickle=True)
        subjects = [str(s) for s in data["subjects"]]
        maps = data["corr__all"]
        for subject, row in zip(subjects, maps):
            per_subject.setdefault(subject, []).append(row)
    out = {}
    for subject, rows in per_subject.items():
        z = np.arctanh(np.clip(np.stack(rows), -_CLIP, _CLIP))
        with np.errstate(invalid="ignore"):
            out[subject] = np.tanh(np.nanmean(z, axis=0))
    return out


def paired_delta(a: str, b: str) -> tuple[np.ndarray, list[str]]:
    """Per-subject (a - b) in Fisher-z, over subjects present in both."""
    A, B = subject_maps(a), subject_maps(b)
    keys = sorted(set(A) & set(B))
    z = lambda m: np.arctanh(np.clip(m, -_CLIP, _CLIP))
    return np.stack([z(A[k]) - z(B[k]) for k in keys]), keys


def report(name: str, values: np.ndarray, subjects: list[str], networks: np.ndarray) -> dict:
    res = vertex_group_ttest(values, correlations=False, alternative="two-sided")
    sig = res.significant
    tested = res.tested
    pos = sig & (res.mean_value > 0)
    print(f"\n=== {name} ===   n={len(subjects)} subjects, {tested.sum():,} vertices tested")
    print(f"  significant (q<.05): {sig.sum():,} vertices ({sig.sum()/max(tested.sum(),1):.1%} of tested)"
          f"   of which deficit>0: {pos.sum():,}")
    if sig.sum():
        rows = []
        for net in range(1, 18):
            m = (networks == net) & tested
            if m.sum() < 30:
                continue
            frac = (sig & m).sum() / m.sum()
            rows.append((frac, np.nanmean(res.mean_value[m]), net, int(m.sum())))
        rows.sort(reverse=True)
        print(f"  {'network':24s} {'% sig':>7s} {'mean Δ(z)':>10s} {'vertices':>9s}")
        for frac, mean, net, n in rows[:8]:
            print(f"  {YEO17.get(net, str(net)):24s} {frac:7.1%} {mean:10.4f} {n:9,d}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", mean_value=res.mean_value, t=res.t, p=res.p,
                        q=res.q, significant=sig, tested=tested,
                        subjects=np.array(subjects), per_subject=values.astype(np.float32))
    return {"name": name, "n": len(subjects), "n_sig": int(sig.sum())}


def main() -> None:
    networks = np.load(YEO)

    human, ks_h = paired_delta("paired_h2h_marseille", "paired_r2h_marseille")
    robot, ks_r = paired_delta("paired_r2r_marseille", "paired_h2r_marseille")
    report("human_deficit", human, ks_h, networks)
    report("robot_deficit", robot, ks_r, networks)

    assert ks_h == ks_r, "paired arms must share subjects for the interaction"
    report("interaction", human - robot, ks_h, networks)

    # NeuroEngage: disjoint cohorts, so an unpaired Welch test rather than vertex_group_ttest.
    A, B = subject_maps("ne_loro_h2h"), subject_maps("ne_loro_r2r")
    a = np.arctanh(np.clip(np.stack([A[k] for k in sorted(A)]), -_CLIP, _CLIP))
    b = np.arctanh(np.clip(np.stack([B[k] for k in sorted(B)]), -_CLIP, _CLIP))
    finite = np.isfinite(a).all(0) & np.isfinite(b).all(0)
    t, p = stats.ttest_ind(a[:, finite], b[:, finite], equal_var=False)
    order = np.argsort(p)
    m = finite.sum()
    q_sorted = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    q = np.empty(m); q[order] = np.clip(q_sorted, 0, 1)
    sig = np.zeros(20484, bool); sig[np.where(finite)[0][q < 0.05]] = True
    print(f"\n=== ne_condition (UNPAIRED: {a.shape[0]} vs {b.shape[0]} subjects) ===")
    print(f"  {m:,} vertices tested, significant (q<.05): {sig.sum():,}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "ne_condition.npz", tested=finite, significant=sig,
                        mean_h2h=np.tanh(a.mean(0)), mean_r2r=np.tanh(b.mean(0)))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
