#!/usr/bin/env python
"""Why do identical embeddings predict Marseille BOLD ~2x better than NeuroEngage BOLD?

The transfer grids report Marseille LORO 0.295/0.274 against NeuroEngage 0.186/0.180,
and Marseille LOSO 0.177 against NeuroEngage 0.077. The feature extractors are byte-identical
across the two corpora (same TRIBE encoders, same modality tree, `datasets_clean/`), so the gap
lives in the *targets* and in the *task/acquisition structure*, not in the embeddings.

This script decomposes it, using only artefacts already on disk -- no GPU, nothing retrained:

  design  : scale and segmentation facts per corpus (runs, TRs, segments per scanner run)
  signal  : target-side BOLD properties -- AR(1), spectral split, within-segment trend
            variance, effective DoF, and the key one: *time-locked stereotypy*, how well one
            segment's BOLD predicts another segment of the same subject aligned by TR index.
  decomp  : the accuracy itself, decomposed. Reproduce r; then (a) the mismatched-pairing floor
            (prediction of segment i vs target of segment j), which is the accuracy any
            predictor gets from block structure alone; (b) r after removing each subject's
            segment-average time course from both sides; (c) r after within-segment linear
            detrend; (d) window-length matching -- NeuroEngage scored on 60-TR windows and
            Marseille scored on concatenated z-scored segments.
  brain   : where the accuracy lives. Yeo-17 network profiles for both corpora, their spatial
            correlation, and the per-network Marseille/NeuroEngage ratio.

Usage:
    python code/crosscorpus_diagnosis.py --sections all
    python code/crosscorpus_diagnosis.py --sections design,brain --limit-subjects 3
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
CLEAN = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/datasets_clean")
FT = ROOT / "outputs" / "tribe_finetune"
INTERP = ROOT / "outputs" / "interpretability"
OUT = ROOT / "outputs" / "crosscorpus"
YEO = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/brainai/paper_pipeline/outputs/"
           "11_build_yeo17_mapping/yeo17_fsaverage5.npy")
ARCH = "full_train_dual_audio_linear_fusion"
_CLIP = 0.999999

YEO17 = {
    1: "Visual central", 2: "Visual peripheral", 3: "Somatomotor A", 4: "Somatomotor B",
    5: "Dorsal attention A", 6: "Dorsal attention B", 7: "Salience/VenAttn A",
    8: "Salience/VenAttn B", 9: "Limbic A", 10: "Limbic B", 11: "Control C",
    12: "Control A", 13: "Control B", 14: "Temporal parietal", 15: "Default C",
    16: "Default A", 17: "Default B",
}

# The four cells, each with the LORO arm whose held-out predictions we decompose.
# `arm` is the pooled (both-conditions) LORO arm in each corpus, so the vertex maps compared in
# S4 come from the same training regime on both sides. `interp` is the arm whose per-TR held-out
# predictions were dumped for the Shapley run -- Marseille's is the same pooled arm; NeuroEngage
# only has the pure diagonals dumped, which sit 0.005 below its pooled arm (0.1860 vs 0.1906),
# far inside the SEM, so the decomposition in S3 is unaffected.
CELLS = {
    "MAR-HH": {"tree": "marseille_human", "arm": "paired_b2h_marseille", "interp": "paired_b2h"},
    "MAR-HR": {"tree": "marseille_robot", "arm": "paired_b2r_marseille", "interp": "paired_b2r"},
    "NE-HH": {"tree": "neuroengage_human", "arm": "ne_loro_b2h", "interp": "ne_h2h"},
    "NE-HR": {"tree": "neuroengage_robot", "arm": "ne_loro_b2r", "interp": "ne_r2r"},
}

z = lambda r: np.arctanh(np.clip(r, -_CLIP, _CLIP))


def fisher_mean(rows: np.ndarray, axis=0) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.tanh(np.nanmean(z(rows), axis=axis))


def brain_path(tree: str, run_id: str) -> Path:
    sub = run_id.split("_")[0]
    return CLEAN / tree / sub / "brain" / f"{run_id}_brain.parquet"


def load_target(tree: str, run_id: str) -> np.ndarray:
    """(n_tr, n_vertices) float32, the `time` column dropped."""
    df = pd.read_parquet(brain_path(tree, run_id))
    return df.drop(columns=["time"]).to_numpy(dtype=np.float32)


def corr_cols(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-column Pearson r between two (n_tr, n_vertices) arrays."""
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    na = np.sqrt((a * a).sum(0))
    nb = np.sqrt((b * b).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(0) / (na * nb)


def detrend(x: np.ndarray, order: int = 1) -> np.ndarray:
    n = x.shape[0]
    t = np.linspace(-1, 1, n)
    basis = np.stack([t ** k for k in range(order + 1)], axis=1)
    coef, *_ = np.linalg.lstsq(basis, x, rcond=None)
    return x - basis @ coef


# ─────────────────────────────────────────────────────────────────── design ──
def section_design(limit: int | None) -> dict:
    print("\n" + "=" * 78)
    print("S1  DESIGN AND SCALE  —  what one 'run' means in each corpus")
    print("=" * 78)
    rows = []
    for cell, spec in CELLS.items():
        files = sorted((CLEAN / spec["tree"]).glob("sub-*/brain/*_brain.parquet"))
        subs = sorted({f.name.split("_")[0] for f in files})
        if limit:
            subs = subs[:limit]
            files = [f for f in files if f.name.split("_")[0] in subs]
        lengths, scanner_runs = [], defaultdict(set)
        for f in files:
            stem = f.name.replace("_brain.parquet", "")
            lengths.append(len(pd.read_parquet(f, columns=["time"])))
            m = re.match(r"(sub-\d+)_(run-\d+)", stem)
            scanner_runs[m.group(1)].add(m.group(2))
        lengths = np.array(lengths)
        n_scanner = sum(len(v) for v in scanner_runs.values())
        rows.append(dict(
            cell=cell, subjects=len(subs), segments=len(files),
            segments_per_subject=len(files) / len(subs),
            tr_per_segment=lengths.mean(), tr_min=lengths.min(), tr_max=lengths.max(),
            tr_per_subject=lengths.sum() / len(subs),
            scanner_runs=n_scanner, segments_per_scanner_run=len(files) / n_scanner,
            total_tr=int(lengths.sum()),
        ))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print("\nRead the last two columns: a Marseille 'run' in every split file is one CONVERSATION")
    print("carved out of a longer continuous acquisition, so held-out and training segments come")
    print("from the same scanner run minutes apart. A NeuroEngage 'run' IS the acquisition.")
    df.to_csv(OUT / "s1_design.csv", index=False)
    return {"design": rows}


# ─────────────────────────────────────────────────────────────────── signal ──
def section_signal(limit: int | None) -> dict:
    print("\n" + "=" * 78)
    print("S2  TARGET-SIDE BOLD PROPERTIES  —  measured on the brain parquets only")
    print("=" * 78)
    rows, stereo_rows, prof_rows = [], [], []
    subject_means: dict[str, dict[str, np.ndarray]] = {}
    for cell, spec in CELLS.items():
        files = sorted((CLEAN / spec["tree"]).glob("sub-*/brain/*_brain.parquet"))
        by_sub = defaultdict(list)
        for f in files:
            by_sub[f.name.split("_")[0]].append(f)
        subs = sorted(by_sub)[: limit] if limit else sorted(by_sub)
        ar1, lowf, midf, highf, trendvar, neff, nseg = [], [], [], [], [], [], 0
        for sub in subs:
            segs = []
            for f in by_sub[sub]:
                x = load_target(spec["tree"], f.name.replace("_brain.parquet", ""))
                n = x.shape[0]
                xc = x - x.mean(0, keepdims=True)
                sd = xc.std(0)
                ok = sd > 1e-6
                # AR(1) per vertex
                a = xc[:-1, ok]
                b = xc[1:, ok]
                r1 = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
                ar1.append(np.nanmean(r1))
                # variance in frequency bands (TR = 1 s for every cell -- both trees are
                # resampled to a 1 Hz grid by the exporters)
                p = np.abs(np.fft.rfft(xc[:, ok], axis=0)) ** 2
                fr = np.fft.rfftfreq(n, d=1.0)
                tot = p[1:].sum(0)
                lowf.append(np.nanmean(p[(fr < 0.03) & (fr > 0)].sum(0) / tot))
                midf.append(np.nanmean(p[(fr >= 0.03) & (fr < 0.10)].sum(0) / tot))
                highf.append(np.nanmean(p[fr >= 0.10].sum(0) / tot))
                # variance removed by a within-segment linear trend
                res = detrend(xc[:, ok], order=1)
                trendvar.append(np.nanmean(1 - res.var(0) / xc[:, ok].var(0)))
                # effective DoF for a correlation between two AR(1) series (Bartlett)
                rho = np.nanmean(r1)
                neff.append(n * (1 - rho ** 2) / (1 + rho ** 2))
                segs.append(xc)
                nseg += 1
            # time-locked stereotypy: same subject, different segment, aligned by TR index
            L = min(s.shape[0] for s in segs)
            if len(segs) >= 2:
                stack = np.stack([s[:L] for s in segs])          # (n_seg, L, V)
                pair = []
                for i in range(len(segs)):
                    others = np.delete(np.arange(len(segs)), i)
                    ref = stack[others].mean(0)
                    pair.append(np.nanmean(corr_cols(stack[i], ref)))
                stereo_rows.append(dict(cell=cell, subject=sub, n_seg=len(segs), L=L,
                                        stereotypy=float(np.nanmean(pair))))
                # per-TR-index profile: how much of the block-locked response sits where
                mean_tc = stack.mean(0)                      # (L, V) this subject's mean block
                sd = np.nanstd(mean_tc, axis=1)              # spatial SD of the locked response
                prof_rows.append(dict(cell=cell, subject=sub,
                                      **{f"t{i}": float(v) for i, v in enumerate(sd)}))
                subject_means.setdefault(cell, {})[sub] = mean_tc.astype(np.float32)
        rows.append(dict(cell=cell, n_segments=nseg, ar1=np.mean(ar1),
                         var_lt_0p03Hz=np.mean(lowf), var_0p03_0p1Hz=np.mean(midf),
                         var_gt_0p1Hz=np.mean(highf), linear_trend_var=np.mean(trendvar),
                         n_eff=np.mean(neff)))
    df = pd.DataFrame(rows)
    print("\nPer-segment BOLD structure (mean over vertices, then over segments):")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    st = pd.DataFrame(stereo_rows)
    print("\nTime-locked stereotypy — r(one segment, mean of this subject's other segments),")
    print("aligned by TR index. This is BOLD-to-BOLD: no model, no embeddings. It is the share")
    print("of a held-out segment any predictor can hit by reproducing the generic block shape.")
    print(st.groupby("cell").stereotypy.agg(["mean", "sem", "count"])
            .to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nACROSS-SUBJECT time-locked stereotypy — r(subject A's mean segment, subject B's mean")
    print("segment), aligned by TR index. This is the part of the locked response a GENERIC readout")
    print("can exploit, i.e. what a LOSO model gets for free from the schedule alone.")
    xs_rows = []
    for cell, means in subject_means.items():
        keys = sorted(means)
        L = min(means[k].shape[0] for k in keys)
        stack = np.stack([means[k][:L] for k in keys])
        for i, k in enumerate(keys):
            o = np.delete(np.arange(len(keys)), i)
            xs_rows.append(dict(cell=cell, subject=k,
                                across_subject=float(np.nanmean(
                                    corr_cols(stack[i], stack[o].mean(0))))))
    xs = pd.DataFrame(xs_rows)
    print(xs.groupby("cell").across_subject.agg(["mean", "sem", "count"])
            .to_string(float_format=lambda v: f"{v:.4f}"))
    df.to_csv(OUT / "s2_signal.csv", index=False)
    st.to_csv(OUT / "s2_stereotypy.csv", index=False)
    xs.to_csv(OUT / "s2_across_subject.csv", index=False)
    pd.DataFrame(prof_rows).to_csv(OUT / "s2_locked_profile.csv", index=False)
    return {"signal": rows,
            "stereotypy": st.groupby("cell").stereotypy.mean().to_dict(),
            "across_subject": xs.groupby("cell").across_subject.mean().to_dict()}


# ─────────────────────────────────────────────────────────────────── decomp ──
def _load_predictions(interp: str) -> list[dict]:
    """One dict per fold: run_ids, subjects, and a list of (n_tr, V) prediction blocks."""
    folds = []
    for path in sorted((INTERP / interp / "shapley_modality" / ARCH).glob("fold-*/full_model_predictions.npz")):
        d = np.load(path, allow_pickle=True)
        pred = d["predictions"]
        lens = d["run_lengths"]
        bounds = np.concatenate([[0], np.cumsum(lens)])
        folds.append(dict(
            fold=int(path.parent.name.split("-")[1]),
            run_ids=[str(r) for r in d["run_ids"]],
            subjects=[str(s) for s in d["subjects"]],
            blocks=[pred[bounds[i]:bounds[i + 1]] for i in range(len(lens))],
        ))
    return folds


def section_decomp(limit: int | None, window: int = 60) -> dict:
    print("\n" + "=" * 78)
    print("S3  DECOMPOSING THE ACCURACY  —  held-out predictions vs targets")
    print("=" * 78)
    out_rows = []
    for cell, spec in CELLS.items():
        folds = _load_predictions(spec["interp"])
        if not folds:
            print(f"  ! no predictions for {cell} ({spec['interp']})")
            continue
        # gather per-subject, per-segment (pred, target) pairs across folds
        keep = sorted({s for fo in folds for s in fo["subjects"]})
        if limit:
            keep = keep[:limit]
        keep = set(keep)
        per_sub = defaultdict(list)
        for f in folds:
            for run_id, sub, blk in zip(f["run_ids"], f["subjects"], f["blocks"]):
                if sub not in keep:
                    continue
                tgt = load_target(spec["tree"], run_id)
                n = min(len(tgt), len(blk))
                per_sub[sub].append((run_id, blk[:n].astype(np.float32), tgt[:n]))
        for sub, segs in per_sub.items():
            L = min(p.shape[0] for _, p, _ in segs)
            preds = np.stack([p[:L] for _, p, _ in segs])
            tgts = np.stack([t[:L] for _, _, t in segs])
            k = len(segs)

            matched = np.array([np.nanmean(corr_cols(preds[i], tgts[i])) for i in range(k)])

            # (a) mismatched pairing: this segment's prediction against another segment's target
            mism = []
            for i in range(k):
                for j in range(k):
                    if i != j:
                        mism.append(np.nanmean(corr_cols(preds[i], tgts[j])))
            # (b) remove each subject's leave-one-out segment-average from both sides
            destereo = []
            for i in range(k):
                o = np.delete(np.arange(k), i)
                destereo.append(np.nanmean(corr_cols(preds[i] - preds[o].mean(0),
                                                     tgts[i] - tgts[o].mean(0))))
            # (c) within-segment linear detrend of both sides
            det = [np.nanmean(corr_cols(detrend(preds[i]), detrend(tgts[i]))) for i in range(k)]
            # (d) window-length matching
            if L > window:                      # NeuroEngage: score inside 60-TR windows
                w = []
                for i in range(k):
                    for s in range(0, L - window + 1, window):
                        w.append(np.nanmean(corr_cols(preds[i, s:s + window],
                                                      tgts[i, s:s + window])))
                windowed = float(np.nanmean(w))
                pooled = float(np.nanmean(matched))
            else:                               # Marseille: pool z-scored segments to one series
                zp = np.concatenate([(preds[i] - preds[i].mean(0)) / (preds[i].std(0) + 1e-8)
                                     for i in range(k)])
                zt = np.concatenate([(tgts[i] - tgts[i].mean(0)) / (tgts[i].std(0) + 1e-8)
                                     for i in range(k)])
                windowed = float(np.nanmean(matched))
                pooled = float(np.nanmean(corr_cols(zp, zt)))
            out_rows.append(dict(cell=cell, subject=sub, n_seg=k, L=L,
                                 matched=float(np.nanmean(matched)),
                                 mismatched=float(np.nanmean(mism)),
                                 destereotyped=float(np.nanmean(destereo)),
                                 detrended=float(np.nanmean(det)),
                                 windowed_60tr=windowed, pooled_zscored=pooled))
        print(f"  · {cell}: {len(per_sub)} subjects done")
    df = pd.DataFrame(out_rows)
    df.to_csv(OUT / "s3_decomposition.csv", index=False)
    agg = df.groupby("cell")[["matched", "mismatched", "destereotyped", "detrended",
                              "windowed_60tr", "pooled_zscored"]].agg(["mean", "sem"])
    print("\nSubject-level means (n as in the grids):")
    print(agg.to_string(float_format=lambda v: f"{v:.4f}"))
    m = df.groupby("cell")[["matched", "mismatched", "destereotyped"]].mean()
    print("\nShare of the matched accuracy that survives each control:")
    for cell in m.index:
        print(f"  {cell:8s} matched {m.loc[cell,'matched']:.4f} | "
              f"mismatched floor {m.loc[cell,'mismatched']:.4f} "
              f"({m.loc[cell,'mismatched']/m.loc[cell,'matched']:.0%} of it) | "
              f"de-stereotyped {m.loc[cell,'destereotyped']:.4f} "
              f"({m.loc[cell,'destereotyped']/m.loc[cell,'matched']:.0%})")
    return {"decomp": {f"{a}|{b}": float(v) for (a, b), col in agg.items()
                       for a, b in [(a, b)] for v in [col.mean()]}}


# ──────────────────────────────────────────────────────────────────── brain ──
def section_brain(limit: int | None) -> dict:
    print("\n" + "=" * 78)
    print("S4  BRAIN DISTRIBUTION  —  where each corpus' accuracy lives")
    print("=" * 78)
    networks = np.load(YEO)
    maps = {}
    for cell, spec in CELLS.items():
        rows, subs = [], []
        for path in sorted((FT / spec["arm"]).glob("fold-*/vertex_maps.npz")):
            d = np.load(path, allow_pickle=True)
            rows.append(d["corr__all"])
            subs += [str(s) for s in d["subjects"]]
        allm = np.concatenate(rows, axis=0)
        per_sub = defaultdict(list)
        for s, row in zip(subs, allm):
            per_sub[s].append(row)
        keys = sorted(per_sub)[: limit] if limit else sorted(per_sub)
        maps[cell] = np.stack([fisher_mean(np.stack(per_sub[k])) for k in keys])
        print(f"  · {cell}: {maps[cell].shape[0]} subjects × {maps[cell].shape[1]} vertices "
              f"(grand mean r = {np.nanmean(fisher_mean(maps[cell])):.4f})")

    grand = {c: fisher_mean(m) for c, m in maps.items()}
    print("\nSpatial correlation between corpora's accuracy maps (over 20,484 vertices):")
    cells = list(CELLS)
    print("           " + "".join(f"{c:>9s}" for c in cells))
    for a in cells:
        line = f"  {a:8s} "
        for b in cells:
            ok = np.isfinite(grand[a]) & np.isfinite(grand[b])
            line += f"{np.corrcoef(grand[a][ok], grand[b][ok])[0,1]:9.3f}"
        print(line)

    print("\nYeo-17 network profile.  'r' = network mean accuracy; 'share' = that network's")
    print("contribution to total cortical Fisher-z, normalised so each corpus sums to 100%.")
    prof = []
    for net in range(1, 18):
        m = networks == net
        row = {"network": YEO17[net], "vertices": int(m.sum())}
        for c in cells:
            row[f"r_{c}"] = float(np.nanmean(grand[c][m]))
        prof.append(row)
    pf = pd.DataFrame(prof)
    for c in cells:
        zt = np.nansum([np.nansum(z(grand[c][networks == n])) for n in range(1, 18)])
        pf[f"share_{c}"] = [np.nansum(z(grand[c][networks == n])) / zt for n in range(1, 18)]
    pf["mar_over_ne"] = pf["r_MAR-HH"] / pf["r_NE-HH"]
    pf = pf.sort_values("r_MAR-HH", ascending=False)
    cols = ["network", "vertices", "r_MAR-HH", "r_MAR-HR", "r_NE-HH", "r_NE-HR",
            "share_MAR-HH", "share_NE-HH", "mar_over_ne"]
    print(pf[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    pf.to_csv(OUT / "s4_network_profile.csv", index=False)

    print("\nConcentration of accuracy:")
    for c in cells:
        g = grand[c]
        ok = np.isfinite(g)
        zz = np.sort(z(g[ok]))[::-1]
        cum = np.cumsum(zz) / zz.sum()
        top10 = cum[int(0.10 * len(zz))]
        print(f"  {c:8s} mean r {np.nanmean(g):.4f} | max {np.nanmax(g):.3f} | "
              f"frac vertices r>0.1 {np.mean(g[ok] > 0.1):.1%} | r>0.3 {np.mean(g[ok] > 0.3):.1%} | "
              f"top-10% vertices hold {top10:.1%} of total z")
    np.savez_compressed(OUT / "s4_maps.npz", **{c: maps[c].astype(np.float32) for c in cells},
                        **{f"grand_{c}": grand[c].astype(np.float32) for c in cells})
    return {"brain": {c: float(np.nanmean(grand[c])) for c in cells}}


# ─────────────────────────────────────────────────────────────── modality ──
def section_modality() -> dict:
    """Shapley per-modality maps, already computed for all four arms.

    Relevant here because the two corpora are in different languages -- Marseille French,
    NeuroEngage Swedish -- and the text encoder is `meta-llama/Llama-3.2-3B`, whose official
    language list includes French and does not include Swedish. Audio is Wav2Vec2-BERT
    (massively multilingual) and video is V-JEPA2 (language-free), so if the language of the
    corpus is part of the gap it should show up as text carrying a smaller share in NeuroEngage.
    """
    print("\n" + "=" * 78)
    print("S5  MODALITY DECOMPOSITION  —  Shapley shares per corpus (text encoder is French-")
    print("     supported Llama-3.2-3B; Marseille is French, NeuroEngage is Swedish)")
    print("=" * 78)
    rows = []
    for cell, spec in CELLS.items():
        files = sorted((INTERP / spec["interp"] / "shapley_modality" / ARCH)
                       .glob("fold-*/shapley_maps.npz"))
        if not files:
            print(f"  ! no shapley maps for {cell}")
            continue
        sh, si, full, mods = [], [], [], None
        for f in files:
            d = np.load(f, allow_pickle=True)
            mods = [str(m) for m in d["modalities"]]
            sh.append(d["shapley"])
            si.append(d["singleton_scores"])
            full.append(d["full_model_vertex_correlation"])
        sh = np.nanmean(np.stack(sh), axis=0)          # (n_mod, V)
        si = np.nanmean(np.stack(si), axis=0)
        full = np.nanmean(np.stack(full), axis=0)
        tot = np.nansum(np.clip(sh, 0, None), axis=0)
        for i, m in enumerate(mods):
            rows.append(dict(cell=cell, modality=m,
                             shapley=float(np.nanmean(sh[i])),
                             share=float(np.nansum(np.clip(sh[i], 0, None)) / np.nansum(tot)),
                             singleton=float(np.nanmean(si[i])),
                             full_model=float(np.nanmean(full))))
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    piv = df.pivot(index="modality", columns="cell", values="share")
    print("\nShare of positive Shapley value (columns sum to 1):")
    print(piv.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nMean vertexwise Shapley (absolute r units):")
    print(df.pivot(index="modality", columns="cell", values="shapley")
            .to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nSingleton (that modality alone):")
    print(df.pivot(index="modality", columns="cell", values="singleton")
            .to_string(float_format=lambda v: f"{v:.4f}"))
    df.to_csv(OUT / "s5_modality.csv", index=False)
    return {"modality": df.to_dict("records")}


# ────────────────────────────────────────────────────────────────── floor ──
MODS = ["audio_operator", "audio_participant", "text", "video"]


def section_floor() -> dict:
    """The modality-free floor, read straight off the Shapley coalition values.

    `shapley_by_subject.npz` stores the accuracy of every coalition including the EMPTY one,
    where all four projected modality tokens are exact zeros (`_zeroed_projectors`, matching
    training-time dropout). The empty coalition is therefore the accuracy the fitted model
    reaches with no input whatsoever -- output driven only by the subject readout row, the
    trunk biases and position in the window. In a block design, position in the window IS
    time-since-block-onset, so this floor measures how much of the reported accuracy is the
    schedule rather than the conversation.
    """
    print("\n" + "=" * 78)
    print("S6  THE MODALITY-FREE FLOOR  —  accuracy with all four inputs zeroed")
    print("=" * 78)
    networks = np.load(YEO)
    rows, net_rows = [], []
    for cell, spec in CELLS.items():
        files = sorted((INTERP / spec["interp"] / "shapley_modality" / ARCH)
                       .glob("fold-*/shapley_by_subject.npz"))
        if not files:
            print(f"  ! no shapley_by_subject for {cell}")
            continue
        per_sub_e, per_sub_f = defaultdict(list), defaultdict(list)
        for f in files:
            d = np.load(f, allow_pickle=True)
            coal = [str(c) for c in d["coalitions"]]
            ie = coal.index("")
            ifull = coal.index(",".join(sorted(MODS)))
            cv = d["coalition_values"]
            for i, sub in enumerate([str(x) for x in d["subjects"]]):
                per_sub_e[sub].append(cv[i, ie])
                per_sub_f[sub].append(cv[i, ifull])
        subs = sorted(per_sub_e)
        emap = np.stack([fisher_mean(np.stack(per_sub_e[s])) for s in subs])
        fmap = np.stack([fisher_mean(np.stack(per_sub_f[s])) for s in subs])
        e = np.nanmean(emap, axis=1)
        fu = np.nanmean(fmap, axis=1)
        gain = np.tanh(z(fmap) - z(emap))            # per-vertex modality-driven gain
        rows.append(dict(cell=cell, n=len(subs), empty=e.mean(),
                         empty_sem=e.std(ddof=1) / np.sqrt(len(e)),
                         full=fu.mean(), full_sem=fu.std(ddof=1) / np.sqrt(len(fu)),
                         frac_from_floor=e.mean() / fu.mean(),
                         modality_driven_z=float(np.nanmean(z(fmap) - z(emap)))))
        for net in range(1, 18):
            m = networks == net
            net_rows.append(dict(cell=cell, network=YEO17[net],
                                 empty=float(np.nanmean(np.nanmean(emap, 0)[m])),
                                 full=float(np.nanmean(np.nanmean(fmap, 0)[m])),
                                 gain_z=float(np.nanmean(np.nanmean(z(fmap) - z(emap), 0)[m]))))
        np.savez_compressed(OUT / f"s6_floor_{cell}.npz", empty=emap.astype(np.float32),
                            full=fmap.astype(np.float32), subjects=np.array(subs))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n'empty' is the model with every modality input zeroed. 'frac_from_floor' is the")
    print("share of the reported accuracy that needs no conversation data at all.")
    print("\nModality-driven accuracy (full − empty, in Fisher-z) is the number the two corpora")
    print("should actually be compared on.")
    nf = pd.DataFrame(net_rows)
    print("\nPer-network, the floor vs the modality-driven gain:")
    print(nf.pivot(index="network", columns="cell", values=["empty", "gain_z"])
            .to_string(float_format=lambda v: f"{v:.3f}"))
    df.to_csv(OUT / "s6_floor.csv", index=False)
    nf.to_csv(OUT / "s6_floor_networks.csv", index=False)
    return {"floor": df.to_dict("records")}


# ────────────────────────────────────────────────────────────────── clock ──
def _clock_basis(n: int, period: int, n_basis: int) -> np.ndarray:
    """Raised-cosine basis over position-within-period. (n, n_basis)."""
    pos = (np.arange(n) % period) / period
    centres = np.linspace(0, 1, n_basis)
    width = 1.5 / (n_basis - 1)
    b = np.cos(np.clip((pos[:, None] - centres[None, :]) / width, -1, 1) * np.pi / 2) ** 2
    return np.concatenate([b, np.ones((n, 1), np.float32)], axis=1).astype(np.float32)


def section_clock(limit: int | None, n_basis: int = 20, alpha: float = 10.0) -> dict:
    """A model with NO embeddings: predict BOLD from position-in-window alone.

    The trained model sees a 100-TR window (`tribe.window_trs=100`, `stride_trs=100`). A
    Marseille run is one 60-TR conversation block padded to 100, so position-in-window IS
    time-since-block-onset, every time. A NeuroEngage run is 600 TRs cut into six windows, so
    position-in-window is (t mod 100) -- unrelated to anything in the conversation. This fits
    exactly that clock, leave-one-segment-out per subject, and reports the held-out accuracy an
    encoding model can reach knowing only the clock.

    For NeuroEngage a second, deliberately generous clock is also fitted: position within the
    600-TR run, which the model cannot exploit but which bounds the effect from above.
    """
    print("\n" + "=" * 78)
    print("S7  CLOCK-ONLY ENCODING MODEL  —  no embeddings, position-in-window only")
    print("=" * 78)
    rows = []
    for cell, spec in CELLS.items():
        files = sorted((CLEAN / spec["tree"]).glob("sub-*/brain/*_brain.parquet"))
        by_sub = defaultdict(list)
        for f in files:
            by_sub[f.name.split("_")[0]].append(f)
        subs = sorted(by_sub)[: limit] if limit else sorted(by_sub)
        # per-subject sum of segments, kept in Fisher-z-free form so a generic (leave-one-
        # SUBJECT-out) clock fit can be assembled without holding every segment in memory
        seg_by_sub, ssum, scount = {}, {}, {}
        for sub in subs:
            segs = [load_target(spec["tree"], f.name.replace("_brain.parquet", ""))
                    for f in by_sub[sub]]
            L = min(s.shape[0] for s in segs)
            segs = [s[:L] - s[:L].mean(0, keepdims=True) for s in segs]
            seg_by_sub[sub] = segs
            ssum[sub] = np.sum(np.stack(segs), axis=0)
            scount[sub] = len(segs)
        Lmin = min(s[0].shape[0] for s in seg_by_sub.values())
        for sub in subs:
            segs = seg_by_sub[sub]
            L = segs[0].shape[0]
            clocks = {"window_100": _clock_basis(L, 100, n_basis)}
            if L > 100:
                clocks["full_run"] = _clock_basis(L, L, n_basis)
            for name, X in clocks.items():
                held = []
                for i in range(len(segs)):
                    tr = np.delete(np.arange(len(segs)), i)
                    Xt = np.tile(X, (len(tr), 1))
                    Yt = np.concatenate([segs[j] for j in tr])
                    G = Xt.T @ Xt + alpha * np.eye(X.shape[1], dtype=np.float32)
                    W = np.linalg.solve(G, Xt.T @ Yt)
                    held.append(np.nanmean(corr_cols(X @ W, segs[i])))
                rows.append(dict(cell=cell, subject=sub, clock=name,
                                 r=float(np.nanmean(held)), n_seg=len(segs), L=L))
            # LOSO analogue: fit the clock on every OTHER subject, test on this one.
            # This is the regime the Grid-1 numbers live in -- a generic readout row.
            X = _clock_basis(Lmin, 100, n_basis)
            other = [s for s in subs if s != sub]
            Yt = np.sum(np.stack([ssum[s][:Lmin] for s in other]), axis=0)
            n_seg_other = sum(scount[s] for s in other)
            G = float(n_seg_other) * (X.T @ X) + alpha * np.eye(X.shape[1], dtype=np.float32)
            W = np.linalg.solve(G, X.T @ Yt)
            pred = X @ W
            r = [np.nanmean(corr_cols(pred, sg[:Lmin])) for sg in segs]
            rows.append(dict(cell=cell, subject=sub, clock="window_100_LOSO",
                             r=float(np.nanmean(r)), n_seg=len(segs), L=Lmin))
        print(f"  · {cell}: {len(subs)} subjects")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "s7_clock.csv", index=False)
    print("\nHeld-out vertexwise r from the clock alone (subject-level mean ± SEM):")
    print(df.groupby(["cell", "clock"]).r.agg(["mean", "sem", "count"])
            .to_string(float_format=lambda v: f"{v:.4f}"))
    means = df.groupby(["cell", "clock"]).r.mean()
    return {"clock": {f"{c}|{k}": float(v) for (c, k), v in means.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="all")
    ap.add_argument("--limit-subjects", type=int, default=None)
    ap.add_argument("--window", type=int, default=60)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    want = ({"design", "signal", "decomp", "brain", "modality", "floor", "clock"}
            if args.sections == "all"
            else set(args.sections.split(",")))
    summary = {}
    if "design" in want:
        summary |= section_design(args.limit_subjects)
    if "signal" in want:
        summary |= section_signal(args.limit_subjects)
    if "decomp" in want:
        summary |= section_decomp(args.limit_subjects, args.window)
    if "brain" in want:
        summary |= section_brain(args.limit_subjects)
    if "modality" in want:
        summary |= section_modality()
    if "floor" in want:
        summary |= section_floor()
    if "clock" in want:
        summary |= section_clock(args.limit_subjects)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
