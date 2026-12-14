#!/usr/bin/env python
"""Per-network Shapley: where each input channel earns its accuracy, and whether that
differs between conversation partners -- in both corpora.

Two things this adds to R8, which only ever looked at total accuracy:

  1. A validity check the page never ran. If the decomposition is meaningful, the partner's
     voice should earn its accuracy in auditory cortex and the video channel in visual
     cortex. If instead every channel looks the same everywhere, the modality story in R3
     is not localisable and should not be read spatially.
  2. NeuroEngage alongside Marseille. NE is the sharper test of the partner effect than its
     unpaired n makes it look: both its conditions carry the SAME human operator's voice, so
     speech is held constant by design and any condition effect there has to be visual.

UNITS -- deliberately different from `yeo_contrasts.py`. A Shapley value is a difference of
correlations, not a correlation, so it is aggregated by a PLAIN mean over vertices and folds,
never through `fisher_mean`. Fisher-z is the right transform for r and the wrong one for a
difference of r: it also breaks the property that makes a Shapley value worth having, that the
four channels sum to (full model - empty model). The existing pipeline does route Shapley
through `arctanh` when averaging (`explainability.py:371`, `shapley_contrast.py:80`); at the
magnitudes here (<=0.05) that inflates by <=0.08%, so it changes nothing, but it is not
repeated here.

    sbatch code/yeo_shapley_networks.sbatch
"""
from __future__ import annotations

import csv
import glob
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
YEO = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/brainai/paper_pipeline/outputs/"
           "11_build_yeo17_mapping/yeo17_fsaverage5.npy")
OUT = ROOT / "outputs" / "yeo_contrasts"
INTERP = ROOT / "outputs" / "interpretability"

YEO17 = {
    1: "Visual central", 2: "Visual peripheral", 3: "Somatomotor A", 4: "Somatomotor B",
    5: "Dorsal attention A", 6: "Dorsal attention B", 7: "Salience/VenAttn A",
    8: "Salience/VenAttn B", 9: "Limbic A", 10: "Limbic B", 11: "Control C",
    12: "Control A", 13: "Control B", 14: "Temporal parietal", 15: "Default C",
    16: "Default A", 17: "Default B",
}
NICE = {
    "text_without_tags": "text",
    "audio_operator": "partner's voice",
    "audio_participant": "own voice",
    "video": "partner's appearance",
}
# (corpus, human-scored arm, robot-scored arm, paired?)
CORPORA = [
    ("Marseille", "paired_b2h", "paired_b2r", True),
    ("NeuroEngage", "ne_b2h", "ne_b2r", False),
]

# The pooled comparison above holds training neutral and is the unbiased
# condition contrast, but it leaves the *asymmetry* undecomposed: it cannot say whether the two
# generalisation costs are made of different channels, and it never touches NeuroEngage's matched
# diagonals. These are weighted combinations of arms whose Shapley maps are all already on disk
# (10 arms x 5 folds), so this is re-analysis -- no forward passes, no training.
#
# (name, {arm: weight}, paired, blurb)
CONTRASTS = [
    ("deficit_human", {"paired_h2h": +1.0, "paired_r2h": -1.0}, True,
     "cost of robot-training when predicting human, per channel"),
    ("deficit_robot", {"paired_r2r": +1.0, "paired_h2r": -1.0}, True,
     "cost of human-training when predicting robot, per channel"),
    ("interaction", {"paired_h2h": +0.5, "paired_r2r": +0.5,
                     "paired_h2r": -0.5, "paired_r2h": -0.5}, True,
     "matched minus mismatched, averaged over both test sets"),
    ("main_training", {"paired_h2h": +0.5, "paired_h2r": +0.5,
                       "paired_r2h": -0.5, "paired_r2r": -0.5}, True,
     "human- minus robot-trained, averaged over both test sets"),
    ("ne_cond_matched", {"ne_h2h": +1.0, "ne_r2r": -1.0}, False,
     "NeuroEngage matched diagonals, per channel (unpaired cohorts)"),
    # RQ2: does adding the other condition change WHICH channels the model relies on, or only
    # how well it uses the same ones? Both arms of each pair are scored on the same held-out
    # runs and differ only in whether the training set contained the other condition.
    ("pool_shift_human", {"paired_b2h": +1.0, "paired_h2h": -1.0}, True,
     "pooled minus human-only, both scored on human runs"),
    ("pool_shift_robot", {"paired_b2r": +1.0, "paired_r2r": -1.0}, True,
     "pooled minus robot-only, both scored on robot runs"),
]


def load_arm(arm: str) -> tuple[dict[str, np.ndarray], list[str]]:
    """{subject: (n_modalities, n_vertices)} averaged over that subject's folds."""
    files = sorted(glob.glob(str(INTERP / arm / "shapley_modality" / "*" / "fold-*" /
                                 "shapley_by_subject.npz")))
    if not files:
        raise SystemExit(f"no shapley_by_subject.npz under {INTERP / arm}")
    per_subject: dict[str, list[np.ndarray]] = {}
    modalities = None
    for path in files:
        data = np.load(path, allow_pickle=True)
        names = [str(m) for m in data["modalities"]]
        if modalities is None:
            modalities = names
        elif names != modalities:
            raise SystemExit(f"modality order differs in {path}")
        for subject, block in zip([str(s) for s in data["subjects"]], data["shapley"]):
            per_subject.setdefault(subject, []).append(np.asarray(block, dtype=np.float64))
    # Plain mean over folds: these are differences of r, not correlations.
    return {s: np.nanmean(np.stack(v), axis=0) for s, v in per_subject.items()}, modalities


def by_network(block: np.ndarray, networks: np.ndarray) -> np.ndarray:
    """(n_modalities, n_vertices) -> (n_modalities, 17), plain mean inside each network."""
    out = np.full((block.shape[0], 17), np.nan)
    for index, net in enumerate(range(1, 18)):
        mask = networks == net
        if mask.any():
            out[:, index] = np.nanmean(block[:, mask], axis=1)
    return out


def holm(pvalues: list[float]) -> list[float]:
    finite = [i for i, p in enumerate(pvalues) if np.isfinite(p)]
    adjusted = [float("nan")] * len(pvalues)
    running, m = 0.0, len(finite)
    for rank, index in enumerate(sorted(finite, key=lambda i: pvalues[i])):
        running = max(running, min(1.0, (m - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    networks = np.load(YEO)
    rows: list[dict] = []

    for corpus, arm_h, arm_r, paired in CORPORA:
        maps_h, modalities = load_arm(arm_h)
        maps_r, _ = load_arm(arm_r)
        subs_h, subs_r = sorted(maps_h), sorted(maps_r)
        net_h = np.stack([by_network(maps_h[s], networks) for s in subs_h])  # subj x mod x 17
        net_r = np.stack([by_network(maps_r[s], networks) for s in subs_r])
        shared = sorted(set(subs_h) & set(subs_r)) if paired else []
        print(f"\n=== {corpus} === {arm_h} n={len(subs_h)}   {arm_r} n={len(subs_r)}"
              f"   {'PAIRED, ' + str(len(shared)) + ' shared' if paired else 'UNPAIRED (disjoint cohorts)'}")

        # Each channel's SHARE of the accuracy the four channels explain inside a network.
        # Raw Shapley carries the same ceiling confound as raw accuracy -- a well-predicted
        # network hands every channel a bigger number -- so a claim of the form "the voice
        # earns its accuracy HERE" has to be made on the share, not the magnitude. Negative
        # Shapley values (a channel that hurts) are floored at zero for the denominator only.
        mean_h = net_h.mean(axis=0)                      # modalities x 17
        denominator = np.clip(mean_h, 0, None).sum(axis=0)
        shares = np.divide(np.clip(mean_h, 0, None), denominator,
                           out=np.full_like(mean_h, np.nan), where=denominator > 1e-9)

        for m_index, modality in enumerate(modalities):
            # (a) how much this channel contributes, per network, scored on human runs
            values = net_h[:, m_index, :]
            t = stats.ttest_1samp(values, 0.0, axis=0, nan_policy="omit")
            q = holm([float(x) for x in np.atleast_1d(t.pvalue)])
            # (b) does that contribution differ between partners?
            if paired:
                idx_h = [subs_h.index(s) for s in shared]
                idx_r = [subs_r.index(s) for s in shared]
                delta = net_h[idx_h, m_index, :] - net_r[idx_r, m_index, :]
                dt = stats.ttest_1samp(delta, 0.0, axis=0, nan_policy="omit")
                d_mean, d_p = delta.mean(axis=0), np.atleast_1d(dt.pvalue)
            else:
                dt = stats.ttest_ind(net_h[:, m_index, :], net_r[:, m_index, :],
                                     equal_var=False, nan_policy="omit")
                d_mean = net_h[:, m_index, :].mean(axis=0) - net_r[:, m_index, :].mean(axis=0)
                d_p = np.atleast_1d(dt.pvalue)
            dq = holm([float(x) for x in d_p])

            order = np.argsort(-values.mean(axis=0))
            share = shares[m_index]
            top = ", ".join(f"{YEO17[o + 1]} {values.mean(axis=0)[o]:.4f}" for o in order[:3])
            n_sig_d = int(np.sum(np.array(dq) < 0.05))
            share_order = np.argsort(-share)
            top_share = ", ".join(f"{YEO17[o + 1]} {100 * share[o]:.0f}%" for o in share_order[:3])
            print(f"  {NICE.get(modality, modality):22s}")
            print(f"      magnitude  top: {top}")
            print(f"      SHARE      top: {top_share}   (ceiling-free)")
            print(f"      partner difference resolved in {n_sig_d}/17 networks")

            for i in range(17):
                rows.append({
                    "corpus": corpus, "modality": modality, "label": NICE.get(modality, modality),
                    "network_id": i + 1, "network": YEO17[i + 1],
                    "n_human": len(subs_h), "n_robot": len(subs_r), "paired": int(paired),
                    "shapley_human": float(values.mean(axis=0)[i]),
                    "share_human": float(share[i]),
                    "shapley_robot": float(net_r[:, m_index, i].mean()),
                    "p_holm_nonzero": float(q[i]),
                    "delta_human_minus_robot": float(d_mean[i]),
                    "p_holm_delta": float(dq[i]),
                })

    path = OUT / "network_shapley.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwritten to {path}  ({len(rows)} rows)")

    contrast_rows = run_contrasts(networks)
    path = OUT / "network_shapley_contrasts.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(contrast_rows[0]))
        writer.writeheader()
        writer.writerows(contrast_rows)
    print(f"\nwritten to {path}  ({len(contrast_rows)} rows)")


def run_contrasts(networks: np.ndarray) -> list[dict]:
    """Weighted combinations of arms, per modality per network, tested across subjects."""
    cache: dict[str, tuple[dict[str, np.ndarray], list[str]]] = {}
    rows: list[dict] = []

    for name, weights, paired, blurb in CONTRASTS:
        for arm in weights:
            if arm not in cache:
                maps, modalities = load_arm(arm)
                cache[arm] = ({s: by_network(block, networks) for s, block in maps.items()},
                              modalities)
        modalities = cache[next(iter(weights))][1]
        arms = list(weights)

        if paired:
            shared = sorted(set.intersection(*[set(cache[a][0]) for a in arms]))
            stacked = sum(weights[a] * np.stack([cache[a][0][s] for s in shared]) for a in arms)
            n_left = n_right = len(shared)
        else:
            # only defined for a 2-arm +1/-1 contrast between disjoint cohorts
            left, right = [a for a in arms if weights[a] > 0][0], [a for a in arms if weights[a] < 0][0]
            subs_l, subs_r = sorted(cache[left][0]), sorted(cache[right][0])
            stack_l = np.stack([cache[left][0][s] for s in subs_l])
            stack_r = np.stack([cache[right][0][s] for s in subs_r])
            n_left, n_right = len(subs_l), len(subs_r)

        print(f"\n=== {name} === {blurb}")
        print(f"    arms: " + ", ".join(f"{w:+.1f} {a}" for a, w in weights.items())
              + f"   {'PAIRED n=' + str(n_left) if paired else f'UNPAIRED {n_left}v{n_right}'}")

        for m_index, modality in enumerate(modalities):
            if paired:
                values = stacked[:, m_index, :]
                t = stats.ttest_1samp(values, 0.0, axis=0, nan_policy="omit")
                mean, pvalues = values.mean(axis=0), np.atleast_1d(t.pvalue)
                dz = mean / values.std(axis=0, ddof=1)
            else:
                t = stats.ttest_ind(stack_l[:, m_index, :], stack_r[:, m_index, :],
                                    equal_var=False, nan_policy="omit")
                mean = stack_l[:, m_index, :].mean(axis=0) - stack_r[:, m_index, :].mean(axis=0)
                pvalues = np.atleast_1d(t.pvalue)
                pooled = np.sqrt((stack_l[:, m_index, :].var(axis=0, ddof=1)
                                  + stack_r[:, m_index, :].var(axis=0, ddof=1)) / 2)
                dz = np.divide(mean, pooled, out=np.full_like(mean, np.nan), where=pooled > 1e-12)
            q = holm([float(x) for x in pvalues])
            order = np.argsort(-np.abs(mean))
            n_sig = int(np.sum(np.array(q) < 0.05))
            top = ", ".join(f"{YEO17[o + 1]} {mean[o]:+.4f}" for o in order[:3])
            print(f"  {NICE.get(modality, modality):22s} resolved {n_sig:2d}/17   largest: {top}")
            for i in range(17):
                rows.append({
                    "contrast": name, "modality": modality,
                    "label": NICE.get(modality, modality),
                    "network_id": i + 1, "network": YEO17[i + 1],
                    "n_left": n_left, "n_right": n_right, "paired": int(paired),
                    "mean_delta": float(mean[i]), "d_z": float(dz[i]),
                    "p_holm": float(q[i]),
                })
    return rows


if __name__ == "__main__":
    main()
