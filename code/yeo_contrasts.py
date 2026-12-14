#!/usr/bin/env python
"""Yeo-17 network-level inferential contrasts, with the full schema restored.

Rewritten 2026-09-17. The file this replaces was an 85-line print-only script that read
`outputs/deficit_maps/*.npz` and emitted no CSV -- it had overwritten the script that actually
produced `outputs/yeo_contrasts/network_contrasts.csv` (the "provenance trap" noted in
the network analysis). This restores the CSV schema, the ceiling normalisation, the sign-flip
permutation and the Holm correction, and reads the per-subject vertex maps directly so that
nothing depends on which arms happen to be present in the aggregation tables.

Why network-level at all
------------------------
Every arm in `outputs/tribe_finetune/` stores `corr__<state>` of shape (n_runs, n_vertices) per
fold. Averaging within a Yeo-17 network first and testing 17 network means corrects over 17
comparisons rather than ~20,000, so a spatially diffuse effect that no single vertex survives
FDR for is still detectable. The trade is spatial resolution for sensitivity, and it is only
legitimate for effects expected to be spatially extended -- a focal effect is diluted by the
network average. Both readings belong side by side; this file is the sensitive one, and
`deficit_maps.py`'s significant-vertex counts are the spatially resolved one. THEY ARE NOT THE
SAME TEST and their numbers must never be compared directly.

Unit of measurement = network. Unit of replication = participant.

The quotable quantity is `relative`
-----------------------------------
Raw Fisher-z differences are bounded by each network's own predictability, so a network that is
simply easier to predict shows a larger raw difference for the same underlying effect. Every
contrast therefore also reports `relative` = mean_dz / baseline_z, where the baseline is the
network's accuracy in the contrast's REFERENCE arm (the second arm named).

`relative_sym` = mean_dz / baseline_sym_z divides instead by the mean of the two arms. Use it
where neither arm is a reference: `cond_pooled` is one pooled model on two test sets, and
dividing by the robot cell alone both inflates the effect and makes the quoted number depend on
which test set happened to be named second. Use `relative` where one arm genuinely is the
reference the other is compared against -- the deficits, where the mismatched model is what the
matched one has to beat. `relative_sym` is undefined for an interaction, which has four arms.

Inference
---------
  p_t     paired one-sample t (or Welch, for the unpaired NeuroEngage cohorts)
  p_perm  200,000 sign-flips (paired) or label shuffles (unpaired), p = (count + 1) / (N + 1)
  p_holm  Holm-Bonferroni over the 17 networks, applied to p_perm
  sig     '*' q < .05, '**' q < .01, on p_holm

Outputs
-------
  outputs/yeo_contrasts/network_contrasts.csv   one row per contrast x eval_state x network
  outputs/yeo_contrasts/flatness.csv            per contrast x eval_state: is the profile flat?
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
FT = ROOT / "outputs" / "tribe_finetune"
OUT = ROOT / "outputs" / "yeo_contrasts"
YEO = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/brainai/paper_pipeline/outputs/"
           "11_build_yeo17_mapping/yeo17_fsaverage5.npy")

_CLIP = 0.999999
N_PERM = 200_000
STATES = ("all", "comprehension", "production")
MIN_VERTICES = 50

YEO17 = {
    1: "Visual central", 2: "Visual peripheral", 3: "Somatomotor A", 4: "Somatomotor B",
    5: "Dorsal attention A", 6: "Dorsal attention B", 7: "Salience/VenAttn A",
    8: "Salience/VenAttn B", 9: "Limbic A", 10: "Limbic B", 11: "Control C",
    12: "Control A", 13: "Control B", 14: "Temporal parietal", 15: "Default C",
    16: "Default A", 17: "Default B",
}

M = "_marseille"

# name -> (spec, paired)
#   ("simple", a, b)             per-subject z(a) - z(b); baseline = b
#   ("interaction", a, b, c, d)  per-subject [z(a)-z(b)] - [z(c)-z(d)]; baseline = b
#   ("unpaired", a, b)           two independent cohorts; baseline = b
CONTRASTS: dict[str, tuple] = {
    # --- Marseille paired, n=25 -------------------------------------------------------------
    # Varies the TEST set, training fixed: the condition effect.
    "cond_pooled":         ("simple", f"paired_b2h{M}", f"paired_b2r{M}"),
    "testset_human_model": ("simple", f"paired_h2h{M}", f"paired_h2r{M}"),
    "testset_robot_model": ("simple", f"paired_r2h{M}", f"paired_r2r{M}"),
    # Varies the TRAINING set, test fixed: the cost of mismatched training.
    "deficit_human":       ("simple", f"paired_h2h{M}", f"paired_r2h{M}"),
    "deficit_robot":       ("simple", f"paired_r2r{M}", f"paired_h2r{M}"),
    "interaction":         ("interaction", f"paired_h2h{M}", f"paired_r2h{M}",
                            f"paired_r2r{M}", f"paired_h2r{M}"),
    # What pooling buys over the matched single-condition model.
    "pool_gain_human":     ("simple", f"paired_b2h{M}", f"paired_h2h{M}"),
    "pool_gain_robot":     ("simple", f"paired_b2r{M}", f"paired_r2r{M}"),
    # --- NeuroEngage, disjoint cohorts (26 vs 19) --------------------------------------------
    "ne_cond_pooled":      ("unpaired", "ne_loro_b2h", "ne_loro_b2r"),
    "ne_cond_matched":     ("unpaired", "ne_loro_h2h", "ne_loro_r2r"),
}


# --------------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------------
def network_means(arm: str, state: str, networks: np.ndarray) -> dict[str, np.ndarray]:
    """subject -> (17,) Fisher-mean of the per-run Yeo-17 network-average correlations.

    Matches the `yeo17_network_average_correlation` metric the scalar tables carry: the network
    average is taken per RUN, then Fisher-averaged across that subject's runs and folds.
    """
    key = f"corr__{state}"
    per_subject: dict[str, list[np.ndarray]] = {}
    files = sorted((FT / arm).glob("fold-*/vertex_maps.npz"))
    if not files:
        raise SystemExit(f"no vertex_maps.npz under {FT / arm}")
    masks = [(networks == net) for net in range(1, 18)]
    for path in files:
        data = np.load(path, allow_pickle=True)
        if key not in data.files:
            raise SystemExit(f"{path} has no {key} (has {sorted(data.files)})")
        subjects = [str(s) for s in data["subjects"]]
        maps = data[key]
        for subject, row in zip(subjects, maps):
            with np.errstate(invalid="ignore"):
                vals = np.array([np.nanmean(row[m]) if m.sum() >= MIN_VERTICES else np.nan
                                 for m in masks])
            if np.isfinite(vals).any():
                per_subject.setdefault(subject, []).append(vals)
    out = {}
    for subject, rows in per_subject.items():
        z = np.arctanh(np.clip(np.stack(rows), -_CLIP, _CLIP))
        with np.errstate(invalid="ignore"):
            out[subject] = np.nanmean(z, axis=0)          # kept in Fisher-z
    return out


# --------------------------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------------------------
def holm(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    out = np.empty(m)
    out[order] = np.clip(adj, 0, 1)
    return out


def sign_flip_p(values: np.ndarray, rng: np.random.Generator) -> float:
    """Two-sided sign-flip permutation on a paired difference vector."""
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 3:
        return np.nan
    observed = abs(values.mean())
    signs = rng.choice(np.array([-1.0, 1.0]), size=(N_PERM, n))
    null = np.abs((signs * values).mean(axis=1))
    return float((np.sum(null >= observed) + 1) / (N_PERM + 1))


def label_shuffle_p(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> float:
    """Two-sided label-shuffle permutation for two independent cohorts."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    na = len(a)
    if na < 3 or len(b) < 3:
        return np.nan
    pooled = np.concatenate([a, b])
    observed = abs(a.mean() - b.mean())
    idx = np.argsort(rng.random((N_PERM, len(pooled))), axis=1)
    drawn = pooled[idx]
    null = np.abs(drawn[:, :na].mean(axis=1) - drawn[:, na:].mean(axis=1))
    return float((np.sum(null >= observed) + 1) / (N_PERM + 1))


# --------------------------------------------------------------------------------------------
def run_contrast(name: str, spec: tuple, state: str, networks: np.ndarray,
                 rng: np.random.Generator) -> list[dict]:
    kind = spec[0]

    if kind == "unpaired":
        _, arm_a, arm_b = spec
        A, B = network_means(arm_a, state, networks), network_means(arm_b, state, networks)
        ka, kb = sorted(A), sorted(B)
        a_mat = np.stack([A[k] for k in ka])
        b_mat = np.stack([B[k] for k in kb])
        n_label = f"{len(ka)}v{len(kb)}"
        paired = 0
        symmetric_mat = None                              # set per network below
    else:
        arms = spec[1:]
        loaded = {arm: network_means(arm, state, networks) for arm in set(arms)}
        keys = sorted(set.intersection(*(set(loaded[a]) for a in arms)))
        mats = [np.stack([loaded[a][k] for k in keys]) for a in arms]
        if kind == "simple":
            diff = mats[0] - mats[1]
        else:                                             # interaction
            diff = (mats[0] - mats[1]) - (mats[2] - mats[3])
        baseline_mat = mats[1]
        # Symmetric reference: the mean of the two arms rather than whichever was named
        # second.  For a contrast whose two arms are the same model on two test sets there is
        # no principled "reference", and dividing by one of them makes the quoted effect
        # depend on that arbitrary choice.  Undefined for an interaction, which has four.
        symmetric_mat = (mats[0] + mats[1]) / 2 if kind == "simple" else None
        n_label = str(len(keys))
        paired = 1

    rows, p_perm = [], []
    for i in range(17):
        if kind == "unpaired":
            a, b = a_mat[:, i], b_mat[:, i]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if len(a) < 3 or len(b) < 3:
                continue
            mean_dz = a.mean() - b.mean()
            sem = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            pooled_sd = np.sqrt((a.var(ddof=1) * (len(a) - 1) + b.var(ddof=1) * (len(b) - 1))
                                / (len(a) + len(b) - 2))
            d_z = mean_dz / pooled_sd if pooled_sd > 0 else np.nan
            t, p_t = stats.ttest_ind(a, b, equal_var=False)
            pp = label_shuffle_p(a_mat[:, i], b_mat[:, i], rng)
            baseline_z = float(np.nanmean(b_mat[:, i]))
            symmetric_z = float((np.nanmean(a_mat[:, i]) + baseline_z) / 2)
        else:
            d = diff[:, i]
            d = d[np.isfinite(d)]
            if len(d) < 3:
                continue
            mean_dz = d.mean()
            sem = d.std(ddof=1) / np.sqrt(len(d))
            d_z = mean_dz / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan
            t, p_t = stats.ttest_1samp(d, 0.0)
            pp = sign_flip_p(diff[:, i], rng)
            baseline_z = float(np.nanmean(baseline_mat[:, i]))
            symmetric_z = (float(np.nanmean(symmetric_mat[:, i]))
                           if symmetric_mat is not None else float("nan"))

        p_perm.append(pp)
        rows.append({
            "contrast": name, "eval_state": state, "network_id": i + 1,
            "network": YEO17[i + 1], "n_subjects": n_label, "paired": paired,
            "baseline_r": float(np.tanh(baseline_z)), "baseline_z": baseline_z,
            "baseline_sym_z": symmetric_z,
            "baseline_sym_r": float(np.tanh(symmetric_z)),
            "mean_dz": float(mean_dz), "sem_dz": float(sem),
            "relative": float(mean_dz / baseline_z) if baseline_z else np.nan,
            "relative_sym": (float(mean_dz / symmetric_z)
                             if np.isfinite(symmetric_z) and symmetric_z else np.nan),
            "d_z": float(d_z), "t": float(t), "p_t": float(p_t), "p_perm": pp,
        })

    ph = holm(np.array(p_perm))
    for row, q in zip(rows, ph):
        row["p_holm"] = float(q)
        row["sig"] = "**" if q < 0.01 else ("*" if q < 0.05 else "")
    return rows


def flatness_row(rows: list[dict]) -> dict:
    """Is the network profile flat? chi2 on the relative effects, plus the span."""
    rel = np.array([r["relative"] for r in rows], dtype=float)
    sem_rel = np.array([r["sem_dz"] / r["baseline_z"] for r in rows], dtype=float)
    ok = np.isfinite(rel) & np.isfinite(sem_rel) & (sem_rel > 0)
    rel, sem_rel = rel[ok], sem_rel[ok]
    w = 1.0 / sem_rel**2
    grand = float((w * rel).sum() / w.sum())
    chi2 = float((w * (rel - grand) ** 2).sum())
    dof = len(rel) - 1
    lo, hi = float(np.min(rel)), float(np.max(rel))
    return {
        "contrast": rows[0]["contrast"], "eval_state": rows[0]["eval_state"],
        "n_networks": len(rel), "grand_relative": grand, "chi2": chi2, "dof": dof,
        "p_flat": float(stats.chi2.sf(chi2, dof)) if dof > 0 else np.nan,
        "min_relative": lo, "max_relative": hi,
        "span": float(hi / lo) if lo > 0 else np.nan,
    }


# --------------------------------------------------------------------------------------------
def validate(rows: list[dict], reference: Path) -> None:
    """Reproduce-check against the surviving Sep 10 CSV. Marseille arms did not change, so
    their rows MUST match; NeuroEngage rows are expected to move (sub-46_run-01 excluded)."""
    if not reference.exists():
        print(f"\n[validate] no reference at {reference}, skipped")
        return
    ref = {}
    with reference.open() as fh:
        for r in csv.DictReader(fh):
            ref[(r["contrast"], r["eval_state"], r["network"])] = r

    print(f"\n=== validation against {reference.name} ===")
    print(f"  {'contrast':22s} {'state':14s} {'n':>4s}  "
          f"{'max|d mean_dz|':>14s} {'max|d relative|':>15s}  verdict")
    by_contrast: dict[tuple, list] = {}
    for row in rows:
        k = (row["contrast"], row["eval_state"])
        old = ref.get((row["contrast"], row["eval_state"], row["network"]))
        if old is None:
            continue
        by_contrast.setdefault(k, []).append(
            (abs(row["mean_dz"] - float(old["mean_dz"])),
             abs(row["relative"] - float(old["relative"]))))
    for (contrast, state), diffs in sorted(by_contrast.items()):
        dm = max(d[0] for d in diffs)
        dr = max(d[1] for d in diffs)
        verdict = "MATCH" if dm < 1e-6 else ("close" if dm < 1e-3 else "MOVED")
        print(f"  {contrast:22s} {state:14s} {len(diffs):4d}  "
              f"{dm:14.3e} {dr:15.3e}  {verdict}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contrasts", nargs="*", default=None, help="subset of CONTRASTS keys")
    ap.add_argument("--states", nargs="*", default=list(STATES))
    ap.add_argument("--seed", type=int, default=20260917)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    networks = np.load(YEO)
    rng = np.random.default_rng(args.seed)
    names = args.contrasts or list(CONTRASTS)

    all_rows, flat_rows = [], []
    for name in names:
        spec = CONTRASTS[name]
        for state in args.states:
            rows = run_contrast(name, spec, state, networks, rng)
            if not rows:
                print(f"\n=== {name} / {state} === no networks resolved, skipped")
                continue
            all_rows.extend(rows)
            flat_rows.append(flatness_row(rows))
            n_sig = sum(1 for r in rows if r["p_holm"] < 0.05)
            top = sorted(rows, key=lambda r: -abs(r["relative"]))[:3]
            print(f"\n=== {name} / {state} ===  n={rows[0]['n_subjects']}  "
                  f"{n_sig}/{len(rows)} networks at Holm q<.05")
            print(f"  {'network':24s} {'mean dz':>9s} {'relative':>9s} {'d_z':>6s} "
                  f"{'p_perm':>9s} {'p_holm':>9s}")
            for r in sorted(rows, key=lambda r: r["p_holm"]):
                star = r["sig"]
                print(f"  {r['network']:24s} {r['mean_dz']:+9.4f} {r['relative']:+9.4f} "
                      f"{r['d_z']:+6.2f} {r['p_perm']:9.5f} {r['p_holm']:9.5f} {star}")
            print(f"  largest (ceiling-normalised): "
                  + ", ".join(f"{r['network']} {r['relative']:+.1%}" for r in top))

    validate(all_rows, OUT / "network_contrasts.csv")

    if args.no_write:
        print("\n[--no-write] nothing written")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["contrast", "eval_state", "network_id", "network", "n_subjects", "paired",
              "baseline_r", "baseline_z", "baseline_sym_r", "baseline_sym_z",
              "mean_dz", "sem_dz", "relative", "relative_sym", "d_z", "t",
              "p_t", "p_perm", "p_holm", "sig"]
    with (OUT / "network_contrasts.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    with (OUT / "flatness.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat_rows[0]))
        w.writeheader()
        w.writerows(flat_rows)
    print(f"\nwrote {OUT / 'network_contrasts.csv'} ({len(all_rows)} rows) "
          f"and flatness.csv ({len(flat_rows)} rows)")


if __name__ == "__main__":
    main()
