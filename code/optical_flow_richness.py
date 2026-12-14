#!/usr/bin/env python
"""Test 2: a motion measure that owes nothing to V-JEPA.

Everything the richness account rests on is computed from V-JEPA embeddings, so every result
about it inherits whatever that representation does. The static-only arm predicting transfer
cost as well as the untransformed arm (`code/dissimilarity_arms.py`) has two readings: the
mechanism is not motion, or the *decomposition* leaks -- the temporal mean of a
motion-sensitive encoder is not a still frame.

Dense optical flow on the raw partner video settles which. It is unambiguously motion and
carries no appearance or representation quirk. If the optical-flow gap predicts transfer cost,
the motion account stands independently of the embedding and the static-arm result becomes a
statement about the decomposition. If it does not predict, the negative is real.

No OpenCV in this environment, so flow is computed directly: dense Lucas-Kanade on
consecutive grayscale frames, solving the 2x2 structure-tensor system per pixel over a
uniform window,

    [Sxx Sxy] [u]     [Sxt]
    [Sxy Syy] [v]  =  -[Syt]

with pixels whose tensor is ill-conditioned dropped rather than regularised into a number.
Frames are converted to luminance and each frame is normalised to zero mean and unit contrast
before differencing, so a global lighting change does not read as motion. Magnitude is
averaged over retained pixels and over sampled frame pairs, then over that participant's runs
in a condition. The predictor is log(human / robot), as for every other richness measure.

Marseille only: NeuroEngage has no per-conversation video files in this tree.
  sbatch code/optical_flow_richness.sbatch
"""

from __future__ import annotations

import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import uniform_filter

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
MARSEILLE_VIDEO = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/Marseille_data/video")
NE_VIDEO = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr"
                "/human-robot-neuroengage/_extracted/synced_wih_audio")
MARSEILLE_PATTERN = re.compile(
    r"^(?P<subject>sub-\d+)_run-\d+_conv-\d+_(?P<condition>human|robot)\.avi$")
NE_PATTERN = re.compile(r"^(?P<subject>sub-\d+)_(?P<run>run-\d+)_synched\.mp4$")
# Excluded upstream and excluded here, or the flow ratio would not describe the cohorts the
# accuracies come from: sub-44 entirely (corrupt video), sub-46 run-01 (half-length).
NE_EXCLUDE_SUBJECTS = {"sub-44"}
NE_EXCLUDE_RUNS = {("sub-46", "run-01")}

PAIRS_PER_RUN = 60      # frame pairs sampled uniformly through each ~1-minute conversation
WIDTH = 160             # frames are downscaled before differencing; faces stay resolvable
WINDOW = 9              # Lucas-Kanade integration window, pixels
MIN_EIGENVALUE = 1e-4   # below this the 2x2 system is degenerate (flat, textureless patch)


def flow_series(path: Path) -> list[float]:
    """Flow magnitude for one consecutive frame pair per second, streamed.

    A NeuroEngage run is ten minutes; holding its frames would need gigabytes per worker, so
    frames are consumed as they arrive and only the two of each sampled pair are kept. One
    pair per second also matches the density used for Marseille's one-minute conversations,
    which is what makes the two corpora comparable.
    """
    import imageio_ffmpeg

    # NOT pix_fmt="gray": ffmpeg honours it but the reader still sizes its reads for rgb24,
    # so every file hits EOF two thirds of the way through. Decode rgb24 and convert here.
    stream = imageio_ffmpeg.read_frames(
        path, output_params=["-vf", f"scale={WIDTH}:-2"])
    meta = next(stream)
    width, height = meta["size"]
    stride = max(2, int(round(meta.get("fps") or 25)))
    luma = np.array([0.299, 0.587, 0.114], np.float32)

    values: list[float] = []
    held = None
    for index, buf in enumerate(stream):
        phase = index % stride
        if phase > 1:
            continue
        channels = len(buf) // (width * height)
        if channels * width * height != len(buf):
            raise ValueError(f"frame of {len(buf)} bytes is not {width}x{height}")
        frame = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, channels)
        frame = frame[..., 0].astype(np.float32) if channels == 1 else frame[..., :3] @ luma
        if phase == 0:
            held = normalise(frame)
        elif held is not None:
            values.append(flow_magnitude(held, normalise(frame)))
            held = None
    return values


def normalise(frame: np.ndarray) -> np.ndarray:
    """Zero mean, unit contrast. Per frame, so that a global brightness change between two
    frames does not produce a large temporal derivative everywhere and read as motion."""
    values = frame.astype(np.float32)
    values -= values.mean()
    sd = values.std()
    return values / sd if sd > 1e-6 else values


def flow_magnitude(a: np.ndarray, b: np.ndarray) -> float:
    """Mean dense Lucas-Kanade flow magnitude between two normalised frames."""
    iy, ix = np.gradient(0.5 * (a + b))
    it = b - a
    sxx = uniform_filter(ix * ix, WINDOW)
    syy = uniform_filter(iy * iy, WINDOW)
    sxy = uniform_filter(ix * iy, WINDOW)
    sxt = uniform_filter(ix * it, WINDOW)
    syt = uniform_filter(iy * it, WINDOW)

    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    # Smaller eigenvalue of a 2x2 symmetric matrix; guards the textureless-patch case where
    # the aperture problem makes any solution arbitrary.
    smaller = 0.5 * (trace - np.sqrt(np.maximum(trace * trace - 4 * det, 0.0)))
    usable = smaller > MIN_EIGENVALUE
    if not usable.any():
        return float("nan")
    inv_det = np.where(usable, 1.0 / np.where(det == 0, np.nan, det), np.nan)
    u = -inv_det * (syy * sxt - sxy * syt)
    v = -inv_det * (sxx * syt - sxy * sxt)
    return float(np.nanmean(np.sqrt(u[usable] ** 2 + v[usable] ** 2)))


DESCRIBE = None  # set by main() before the pool starts


def run_flow(path: Path) -> tuple[str, str, float]:
    subject, condition = DESCRIBE(path)
    try:
        values = flow_series(path)
    except Exception as exc:                      # a truncated or unreadable file
        print(f"  {path.name}: {type(exc).__name__} {exc}", flush=True)
        return subject, condition, float("nan")
    if not values:
        return subject, condition, float("nan")
    return subject, condition, float(np.nanmean(values))


def marseille_describe(path: Path) -> tuple[str, str]:
    match = MARSEILLE_PATTERN.match(path.name)
    return match["subject"], match["condition"]


def ne_cohorts() -> dict[str, str]:
    """subject -> condition for NeuroEngage, from the table the analyses are built on, so the
    flow ratio describes exactly the cohorts the accuracies come from."""
    runs = pd.read_csv(ROOT / "outputs" / "separability" / "runs.csv")
    runs = runs[(runs["corpus"] == "NeuroEngage") & (runs["modality"] == "video")]
    return dict(zip(runs["subject"], runs["condition"]))


def collect(corpus: str) -> pd.DataFrame:
    """Mean flow per participant per condition, plus the human/robot ratio for the corpus."""
    global DESCRIBE
    if corpus == "Marseille":
        paths = sorted(p for p in MARSEILLE_VIDEO.glob("*.avi") if MARSEILLE_PATTERN.match(p.name))
        DESCRIBE = marseille_describe
    else:
        cohorts = ne_cohorts()
        paths = []
        for path in sorted(NE_VIDEO.glob("*.mp4")):
            match = NE_PATTERN.match(path.name)
            if match is None or match["subject"] not in cohorts:
                continue
            if match["subject"] in NE_EXCLUDE_SUBJECTS:
                continue
            if (match["subject"], match["run"]) in NE_EXCLUDE_RUNS:
                continue
            paths.append(path)
        DESCRIBE = lambda p: (NE_PATTERN.match(p.name)["subject"],
                              cohorts[NE_PATTERN.match(p.name)["subject"]])

    print(f"\n{corpus}: {len(paths)} videos", flush=True)
    per_condition: dict[tuple[str, str], list[float]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=16) as pool:
        for index, (subject, condition, value) in enumerate(pool.map(run_flow, paths), 1):
            if np.isfinite(value):
                per_condition[(subject, condition)].append(value)
            if index % 50 == 0:
                print(f"  {index}/{len(paths)}", flush=True)

    rows = [{"corpus": corpus, "subject": subject, "condition": condition,
             "flow": float(np.mean(values)), "n_runs": len(values)}
            for (subject, condition), values in sorted(per_condition.items())]
    return pd.DataFrame(rows)


def main() -> None:
    out_dir = ROOT / "outputs" / "net_contrasts"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = [collect("Marseille"), collect("NeuroEngage")]
    per_subject = pd.concat(frames, ignore_index=True)
    per_subject.to_csv(out_dir / "optical_flow_per_subject.csv", index=False)

    print("\n" + "=" * 70)
    print("Human / robot optical flow ratio, measured on raw video")
    print("=" * 70)
    for corpus in ("Marseille", "NeuroEngage"):
        sub = per_subject[per_subject["corpus"] == corpus]
        human = sub[sub["condition"] == "human"]["flow"]
        robot = sub[sub["condition"] == "robot"]["flow"]
        print(f"\n{corpus}: human {human.mean():.4f} (n={len(human)})   "
              f"robot {robot.mean():.4f} (n={len(robot)})   "
              f"ratio {human.mean() / robot.mean():.2f}x")
        if corpus == "Marseille":
            # Within-participant: each person has both partners, so the ratio is paired.
            wide = sub.pivot(index="subject", columns="condition", values="flow").dropna()
            ratios = wide["human"] / wide["robot"]
            print(f"  paired: median {ratios.median():.2f}x, "
                  f"human higher for {int((ratios > 1).sum())}/{len(ratios)}")
            gaps = np.log(ratios)
            cost = pd.read_csv(ROOT / "outputs" / "dose_response" / "per_subject.csv")
            cost = cost[cost["modality"] == "video"].set_index("subject")["transfer_cost"]
            shared = sorted(set(gaps.index) & set(cost.index))
            r, p = stats.pearsonr(gaps.loc[shared], cost.loc[shared])
            rho, p_rho = stats.spearmanr(gaps.loc[shared], cost.loc[shared])
            print(f"  flow gap vs transfer cost: r {r:+.3f} (p {p:.4f})  "
                  f"rho {rho:+.3f} (p {p_rho:.4f})  n {len(shared)}")
        else:
            # Between-subject: no paired ratio exists, so report the cohort comparison the
            # draft already uses for NeuroEngage -- robot participants below the human median.
            below = int((robot < human.median()).sum())
            t, p = stats.ttest_ind(human, robot, equal_var=False)
            print(f"  unpaired: robot below the human median for {below}/{len(robot)}, "
                  f"Welch t {t:+.2f}, p {p:.4f}")

    print(f"\nwrote {out_dir / 'optical_flow_per_subject.csv'}")


if __name__ == "__main__":
    main()
