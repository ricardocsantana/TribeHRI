#!/usr/bin/env python
"""Partner motion from face landmarks: scale-free, and split into head and expression.

Dense optical flow (`code/optical_flow_richness.py`) gave a motion measure independent of
V-JEPA, but in downscaled pixels: absolute magnitudes are not comparable between corpora
recorded at 640x480 and 1280x720, so only the within-corpus human/robot ratio could be read.
Face landmarks fix that. Normalising every displacement by the inter-ocular distance of the
same frame removes camera distance, resolution and framing, so the numbers are comparable
across corpora directly rather than only as ratios.

The audit in `code/facemesh_usability.py` licenses this: detection is >= 0.995 in all four
corpus x condition cells and does not differ by condition, so the measure cannot become a
disguised detection rate.

Two quantities per frame pair, 0.1 s apart:

  total       mean landmark displacement, in inter-ocular units. Everything the partner did.
  non-rigid   the same after a similarity transform (translation, rotation, scale) is fitted
              from the first frame's landmarks to the second and removed. What is left is
              expression -- mouth, brows, eyes -- with head pose taken out.

The split matters here because the two robots differ in kind, not only degree: Marseille's
mask is driven by TTS lip-sync with a fixed head, NeuroEngage's by live head, gaze and face
tracking. A supply account that looks at total motion cannot see that; this does.

Diagnostics travel with the measure: detection rate at this sampling, median inter-ocular
distance in pixels (the noise floor is a function of it), and the 10th percentile of
displacement (what the tracker reports when the partner is nearly still, i.e. jitter).

Isolated venv, not `brainai`.  sbatch code/facemesh_motion.sbatch
"""

from __future__ import annotations

import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

USER = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr")
MODELS = USER / ".venvs" / "mediapipe_models"
MARSEILLE_VIDEO = USER / "Marseille_data" / "video"
NE_VIDEO = USER / "human-robot-neuroengage" / "_extracted" / "synced_wih_audio"
TRIBE = USER / "TribeHRI"
OUT = TRIBE / "outputs" / "net_contrasts"

MARSEILLE_PATTERN = re.compile(
    r"^(?P<subject>sub-\d+)_run-\d+_conv-\d+_(?P<condition>human|robot)\.avi$")
NE_PATTERN = re.compile(r"^(?P<subject>sub-\d+)_(?P<run>run-\d+)_synched\.mp4$")
NE_EXCLUDE_SUBJECTS = {"sub-44"}
NE_EXCLUDE_RUNS = {("sub-46", "run-01")}

PAIR_GAP_SECONDS = 0.1      # fixed in time, not frames, so corpora at different fps agree
PAIRS_PER_VIDEO = 200
DECODE_WIDTH = 640
# Outer eye corners in the 478-point mesh; their distance is the scale all motion is in.
LEFT_EYE, RIGHT_EYE = 33, 263


def frames_at(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """Decode once, keep only the frames asked for. Streaming: a ten-minute run at 1280x720
    would otherwise need gigabytes per worker."""
    import imageio_ffmpeg

    stream = imageio_ffmpeg.read_frames(
        path, output_params=["-vf", f"scale={DECODE_WIDTH}:-2"])
    meta = next(stream)
    width, height = meta["size"]
    kept = {}
    for index, buf in enumerate(stream):
        if index in wanted:
            channels = len(buf) // (width * height)
            kept[index] = (np.frombuffer(buf, dtype=np.uint8)
                           .reshape(height, width, channels)[..., :3].copy())
        if len(kept) == len(wanted):
            break
    return kept


def similarity_split(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Umeyama similarity transform taking `a` onto `b`; returns (rigid, non-rigid).

    rigid      transform(a) - a, how far each landmark was carried by head pose alone
    non-rigid  b - transform(a), what no head movement can explain, i.e. expression

    The two need not sum to the total displacement, since they are vector components that can
    oppose each other; they are reported separately rather than as a partition.
    """
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    ca, cb = a - mu_a, b - mu_b
    covariance = cb.T @ ca / len(a)
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(a.shape[1])
    if np.linalg.det(u) * np.linalg.det(vt) < 0:      # reflection is not a head movement
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    variance = (ca ** 2).sum() / len(a)
    scale = float((singular * np.diag(correction)).sum() / variance) if variance > 0 else 1.0
    transformed = (scale * (ca @ rotation.T)) + mu_b
    return transformed - a, b - transformed


def process(task: tuple[Path, str, str, str]) -> dict:
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    path, corpus, subject, condition = task
    row = {"corpus": corpus, "subject": subject, "condition": condition,
           "video": path.name, "error": ""}
    try:
        import imageio_ffmpeg
        probe = imageio_ffmpeg.read_frames(path)
        meta = next(probe)
        probe.close()
        fps = float(meta.get("fps") or 25)
        total = int((meta.get("duration") or 0) * fps)
        gap = max(1, int(round(fps * PAIR_GAP_SECONDS)))
        if total < 4 * gap:
            row["error"] = "too short"
            return row
        starts = np.unique(np.linspace(0, total - gap - 1, PAIRS_PER_VIDEO).astype(int))
        wanted = set(starts) | {int(s) + gap for s in starts}
        frames = frames_at(path, wanted)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row

    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS / "face_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_faces=1))

    cache: dict[int, np.ndarray | None] = {}

    def landmarks(index: int):
        if index not in cache:
            frame = frames.get(index)
            if frame is None:
                cache[index] = None
            else:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                found = landmarker.detect(image).face_landmarks
                if not found:
                    cache[index] = None
                else:
                    height, width = frame.shape[:2]
                    cache[index] = np.array(
                        [[p.x * width, p.y * height] for p in found[0]], dtype=np.float64)
        return cache[index]

    totals, rigids, nonrigids, iods = [], [], [], []
    attempted = 0
    for start in starts:
        attempted += 1
        a, b = landmarks(int(start)), landmarks(int(start) + gap)
        if a is None or b is None:
            continue
        iod = float(np.linalg.norm(a[LEFT_EYE] - a[RIGHT_EYE]))
        if iod < 1e-6:
            continue
        iods.append(iod)
        totals.append(float(np.linalg.norm(b - a, axis=1).mean()) / iod)
        rigid, residual = similarity_split(a, b)
        rigids.append(float(np.linalg.norm(rigid, axis=1).mean()) / iod)
        nonrigids.append(float(np.linalg.norm(residual, axis=1).mean()) / iod)
    landmarker.close()

    if not totals:
        row["error"] = "no usable pairs"
        return row
    row.update({
        "pairs": len(totals), "detection_rate": len(totals) / max(attempted, 1),
        "median_iod_px": float(np.median(iods)),
        # Stability of the normaliser itself. Every motion value is divided by this
        # quantity, so if it wanders the division injects noise rather than removing it.
        "iod_cv": float(np.std(iods) / np.mean(iods)) if np.mean(iods) > 0 else float("nan"),
        "total": float(np.mean(totals)), "rigid": float(np.mean(rigids)),
        "nonrigid": float(np.mean(nonrigids)),
        "total_p10": float(np.percentile(totals, 10)),
        "rigid_p10": float(np.percentile(rigids, 10)),
        "nonrigid_p10": float(np.percentile(nonrigids, 10)),
    })
    return row


def build_tasks() -> list[tuple[Path, str, str, str]]:
    import pandas as pd

    tasks = []
    for path in sorted(MARSEILLE_VIDEO.glob("*.avi")):
        match = MARSEILLE_PATTERN.match(path.name)
        if match:
            tasks.append((path, "Marseille", match["subject"], match["condition"]))

    runs = pd.read_csv(TRIBE / "outputs" / "separability" / "runs.csv")
    runs = runs[(runs["corpus"] == "NeuroEngage") & (runs["modality"] == "video")]
    cohorts = dict(zip(runs["subject"], runs["condition"]))
    for path in sorted(NE_VIDEO.glob("*.mp4")):
        match = NE_PATTERN.match(path.name)
        if match is None or match["subject"] not in cohorts:
            continue
        if match["subject"] in NE_EXCLUDE_SUBJECTS:
            continue
        if (match["subject"], match["run"]) in NE_EXCLUDE_RUNS:
            continue
        tasks.append((path, "NeuroEngage", match["subject"], cohorts[match["subject"]]))
    return tasks


def main() -> None:
    import pandas as pd
    from scipy import stats

    tasks = build_tasks()
    print(f"{len(tasks)} videos", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for index, row in enumerate(pool.map(process, tasks), 1):
            rows.append(row)
            if index % 50 == 0:
                print(f"  {index}/{len(tasks)}", flush=True)

    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "facemesh_motion_per_video.csv", index=False)
    bad = frame[frame["error"] != ""]
    if len(bad):
        print(f"\n{len(bad)} videos unusable:")
        print(bad["error"].value_counts().to_string())
    frame = frame[frame["error"] == ""]

    per_subject = (frame.groupby(["corpus", "subject", "condition"])
                   [["total", "rigid", "nonrigid", "detection_rate",
                     "median_iod_px", "iod_cv"]]
                   .mean().reset_index())
    per_subject.to_csv(OUT / "facemesh_motion_per_subject.csv", index=False)

    print("\n" + "=" * 78)
    print("Diagnostics (these decide whether the measure means anything)")
    print("=" * 78)
    print(f"{'corpus':12s} {'cond':6s} {'n':>3s} {'det rate':>9s} {'iod px':>8s} "
          f"{'total':>8s} {'head':>8s} {'expr':>8s} {'iod cv':>7s} {'head p10':>9s}")
    for (corpus, condition), sub in frame.groupby(["corpus", "condition"]):
        print(f"{corpus:12s} {condition:6s} {sub['subject'].nunique():3d} "
              f"{sub['detection_rate'].mean():9.3f} {sub['median_iod_px'].median():8.1f} "
              f"{sub['total'].mean():8.4f} {sub['rigid'].mean():8.4f} "
              f"{sub['nonrigid'].mean():8.4f} {sub['iod_cv'].mean():7.3f} "
              f"{sub['rigid_p10'].mean():9.4f}")

    print("\n" + "=" * 78)
    print("Human / robot ratio -- now scale-free, so comparable ACROSS corpora")
    print("=" * 78)
    for corpus in ("Marseille", "NeuroEngage"):
        sub = per_subject[per_subject["corpus"] == corpus]
        for measure in ("total", "rigid", "nonrigid"):
            human = sub[sub["condition"] == "human"][measure]
            robot = sub[sub["condition"] == "robot"][measure]
            line = (f"{corpus:12s} {measure:9s} human {human.mean():.4f}  "
                    f"robot {robot.mean():.4f}  ratio {human.mean()/robot.mean():.2f}x")
            if corpus == "Marseille":
                wide = sub.pivot(index="subject", columns="condition", values=measure).dropna()
                ratios = wide["human"] / wide["robot"]
                line += (f"   paired median {ratios.median():.2f}x, "
                         f"human higher {int((ratios > 1).sum())}/{len(ratios)}")
            else:
                t, p = stats.ttest_ind(human, robot, equal_var=False)
                line += f"   Welch t {t:+.2f}, p {p:.4f}"
            print(line)

    print("\n" + "=" * 78)
    print("Marseille dose-response: does the gap predict that participant's transfer cost?")
    print("=" * 78)
    cost = pd.read_csv(TRIBE / "outputs" / "dose_response" / "per_subject.csv")
    cost = cost[cost["modality"] == "video"].set_index("subject")["transfer_cost"]
    sub = per_subject[per_subject["corpus"] == "Marseille"]
    for measure in ("total", "rigid", "nonrigid"):
        wide = sub.pivot(index="subject", columns="condition", values=measure).dropna()
        gap = np.log(wide["human"] / wide["robot"])
        shared = sorted(set(gap.index) & set(cost.index))
        r, p = stats.pearsonr(gap.loc[shared], cost.loc[shared])
        rho, p_rho = stats.spearmanr(gap.loc[shared], cost.loc[shared])
        print(f"  {measure:9s} r {r:+.3f} (p {p:.4f})   rho {rho:+.3f} (p {p_rho:.4f})  "
              f"n {len(shared)}")

    print(f"\nwrote {OUT / 'facemesh_motion_per_subject.csv'}")


if __name__ == "__main__":
    main()
