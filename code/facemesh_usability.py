#!/usr/bin/env python
"""Is MediaPipe Face Mesh usable on these videos at all? Diagnostics only, no regression.

A landmark tracker is a better motion measure than dense flow -- it separates the partner's
face from everything else in frame and gives an interpretable geometry -- but only if it
actually finds the face. Furhat is a back-projected mask, which is exactly the case a face
detector trained on photographs may or may not accept, and the two corpora project different
faces onto it: Marseille a static texture with TTS lip-sync, NeuroEngage a live VR-driven
render. A detection rate that differs by condition would also be fatal in a subtler way --
it would make any downstream motion measure a function of how often the tracker fired rather
than of how much the partner moved.

So this reports, per condition and per corpus, before anything is regressed on anything:

  landmark detection rate   fraction of sampled frames where FaceLandmarker returned a face
  detector detection rate   the same for the lighter BlazeFace detector
  mean detection score      BlazeFace's confidence on the frames where it did fire. The
                            landmark API exposes no per-landmark confidence, so this is the
                            closest thing to "mean landmark confidence" that exists; the
                            landmarker's own thresholds are reported alongside it.

Detection is also run at a low threshold as well as the default, because a rate that collapses
between the two is a different situation from one that is simply low.

Runs in a venv of its own (mediapipe 1.x, Tasks API only), NOT in `brainai`:
  sbatch code/facemesh_usability.sbatch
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
RUNS_CSV = USER / "TribeHRI" / "outputs" / "separability" / "runs.csv"
OUT = USER / "TribeHRI" / "outputs" / "net_contrasts" / "facemesh_usability.csv"

MARSEILLE_PATTERN = re.compile(
    r"^(?P<subject>sub-\d+)_run-\d+_conv-\d+_(?P<condition>human|robot)\.avi$")
NE_PATTERN = re.compile(r"^(?P<subject>sub-\d+)_(?P<run>run-\d+)_synched\.mp4$")
NE_EXCLUDE_SUBJECTS = {"sub-44"}
NE_EXCLUDE_RUNS = {("sub-46", "run-01")}

SECONDS_PER_SAMPLE = 5      # one frame every 5 s; this is a detection-rate audit, not a signal
VIDEOS_PER_CELL = 40        # videos sampled per corpus x condition, enough for a rate
THRESHOLDS = (0.5, 0.1)     # default, and a permissive one


def sample_frames(path: Path) -> list[np.ndarray]:
    """Evenly spaced RGB frames, streamed so a ten-minute run costs nothing to hold."""
    import imageio_ffmpeg

    stream = imageio_ffmpeg.read_frames(path)
    meta = next(stream)
    width, height = meta["size"]
    stride = max(1, int(round((meta.get("fps") or 25) * SECONDS_PER_SAMPLE)))
    frames = []
    for index, buf in enumerate(stream):
        if index % stride:
            continue
        channels = len(buf) // (width * height)
        frames.append(np.frombuffer(buf, dtype=np.uint8)
                      .reshape(height, width, channels)[..., :3].copy())
    return frames


def audit(task: tuple[Path, str, str]) -> dict:
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    path, subject, condition = task
    try:
        frames = sample_frames(path)
    except Exception as exc:
        return {"subject": subject, "condition": condition, "error": f"{type(exc).__name__}: {exc}"}
    if not frames:
        return {"subject": subject, "condition": condition, "error": "no frames"}

    row = {"subject": subject, "condition": condition, "frames": len(frames),
           "height": frames[0].shape[0], "width": frames[0].shape[1], "error": ""}

    for threshold in THRESHOLDS:
        landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODELS / "face_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=threshold,
            min_face_presence_confidence=threshold))
        detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(
                model_asset_path=str(MODELS / "blaze_face_short_range.tflite")),
            running_mode=vision.RunningMode.IMAGE, min_detection_confidence=threshold))

        mesh_hits, det_hits, scores = 0, 0, []
        for frame in frames:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            if landmarker.detect(image).face_landmarks:
                mesh_hits += 1
            detections = detector.detect(image).detections
            if detections:
                det_hits += 1
                scores.append(float(detections[0].categories[0].score))
        landmarker.close()
        detector.close()

        tag = f"{threshold:g}".replace(".", "")
        row[f"mesh_rate_{tag}"] = mesh_hits / len(frames)
        row[f"det_rate_{tag}"] = det_hits / len(frames)
        row[f"det_score_{tag}"] = float(np.mean(scores)) if scores else float("nan")
    return row


def build_tasks() -> list[tuple[Path, str, str]]:
    import pandas as pd

    tasks: list[tuple[Path, str, str]] = []
    by_cell: dict[tuple[str, str], list] = defaultdict(list)

    for path in sorted(MARSEILLE_VIDEO.glob("*.avi")):
        match = MARSEILLE_PATTERN.match(path.name)
        if match:
            by_cell[("Marseille", match["condition"])].append(
                (path, match["subject"], match["condition"]))

    runs = pd.read_csv(RUNS_CSV)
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
        by_cell[("NeuroEngage", cohorts[match["subject"]])].append(
            (path, match["subject"], cohorts[match["subject"]]))

    for (corpus, condition), entries in sorted(by_cell.items()):
        # Spread the sample over participants rather than taking the first N files, which in
        # both corpora would be the first few subjects only.
        step = max(1, len(entries) // VIDEOS_PER_CELL)
        chosen = entries[::step][:VIDEOS_PER_CELL]
        print(f"  {corpus:12s} {condition:6s} {len(chosen):3d} of {len(entries)} videos",
              flush=True)
        tasks.extend(chosen)
    return tasks


def main() -> None:
    import pandas as pd

    print("sampling videos:", flush=True)
    tasks = build_tasks()
    corpus_of = {}
    for path, subject, condition in tasks:
        corpus_of[(subject, condition, path.name)] = (
            "Marseille" if path.suffix == ".avi" else "NeuroEngage")

    rows = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for index, row in enumerate(pool.map(audit, tasks), 1):
            rows.append(row)
            if index % 20 == 0:
                print(f"  audited {index}/{len(tasks)}", flush=True)

    frame = pd.DataFrame(rows)
    frame["corpus"] = [("Marseille" if p.suffix == ".avi" else "NeuroEngage")
                       for p, _, _ in tasks]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False)

    failed = frame[frame["error"] != ""]
    if len(failed):
        print(f"\n{len(failed)} videos failed to read:")
        print(failed[["corpus", "subject", "condition", "error"]].head(10).to_string(index=False))
    frame = frame[frame["error"] == ""]

    print("\n" + "=" * 78)
    print("MediaPipe usability, per corpus x condition "
          f"(one frame every {SECONDS_PER_SAMPLE}s)")
    print("=" * 78)
    header = f"{'corpus':12s} {'cond':6s} {'vids':>4s} {'frames':>7s} {'res':>10s}"
    for threshold in THRESHOLDS:
        header += f" | {'mesh@' + f'{threshold:g}':>9s} {'det@' + f'{threshold:g}':>9s} {'score':>6s}"
    print(header)
    for (corpus, condition), sub in frame.groupby(["corpus", "condition"]):
        line = (f"{corpus:12s} {condition:6s} {len(sub):4d} {int(sub['frames'].sum()):7d} "
                f"{int(sub['width'].iloc[0])}x{int(sub['height'].iloc[0]):<5d}")
        for threshold in THRESHOLDS:
            tag = f"{threshold:g}".replace(".", "")
            line += (f" | {sub[f'mesh_rate_{tag}'].mean():9.3f} "
                     f"{sub[f'det_rate_{tag}'].mean():9.3f} "
                     f"{sub[f'det_score_{tag}'].mean():6.3f}")
        print(line)

    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
