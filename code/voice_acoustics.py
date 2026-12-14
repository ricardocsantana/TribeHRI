#!/usr/bin/env python
"""Partner voice from the raw waveform: is the robot's voice actually a different voice?

The paper's strongest negative control is that the partner's voice channel earns the same
attribution in auditory cortex in both conditions -- "a synthetic voice replacing a human one
costs the model nothing where a voice should be read". That argument only works if the voice
really was replaced. The only evidence on the input side is the Wav2Vec-BERT temporal-variance
ratio, which is 1.18x in Marseille and 1.13x in NeuroEngage: near unity, and a reader is
entitled to read that as "the manipulation barely touched the voice, so of course nothing
happened". Then the null is not a control, it is a failed manipulation.

This is the same move `optical_flow_richness.py` and `facemesh_motion.py` made for video: take
the measure off the encoder and onto the signal. Everything here is computed from the operator
(partner) waveform with numpy and scipy -- no librosa, no encoder, nothing the brain analyses
touch -- and it answers two separable questions that the single variance ratio conflates.

  DISTINCTNESS  Are the two conditions' partner voices acoustically separable at all?
                Leave-one-subject-out classification of condition from per-file descriptors,
                with a label-permutation null. A high AUC means the manipulation landed,
                whatever the variance ratio says.

  RICHNESS      Does the robot's voice supply *less* variation, the way its face supplies less
                motion? Human/robot ratios on prosodic spread (F0 range, intensity dynamics,
                spectral flux), paired within Marseille participants and unpaired in
                NeuroEngage, exactly as the video measures are reported.

These can come apart, and the interesting outcome is that they do: a TTS voice can be utterly
unlike a human voice (distinctness high) while moving through roughly the same amount of
acoustic space per second (richness ratio near 1). That would explain the flat variance ratio
without weakening the control -- and it is a different claim from "the voices are similar".

Descriptors, per file, over automatically detected speech frames only, so that turn structure
and silence cannot drive anything:

  identity/timbre   f0_median_st, hnr_db, spectral_centroid_hz, spectral_tilt_db_oct, MFCC 1-12
  variability       f0_sd_st, f0_range_st, f0_delta_st, intensity_sd_db, spectral_flux,
                    mfcc_total_var
  rhythm            mod_peak_hz, mod_peak_ratio  (envelope modulation spectrum, 1-16 Hz)
  diagnostics       speech_fraction, voiced_fraction, noise_floor_db, snr_db, duration_s

Two validity checks travel with the measure, because both corpora have a way for this to be
measuring the wrong thing:

  * Marseille's operator track is the RIGHT CHANNEL of the raw stereo recording, not a
    separation, and `dialog2brain-preproc/build_separated_audio.py` states in its own docstring
    that the channel assignment was verified for human-human only and NOT for human-robot. If
    it is wrong in the robot condition we would be comparing the confederate against the
    participant. `--check-channels` scores frame energy against the operator SRT intervals in
    both conditions; a collapse in the robot cells would invalidate everything below.
  * The two corpora were recorded on different chains at different sample rates (22.05 kHz
    stereo split vs 44.1 kHz mono), so absolute values are NOT comparable across corpora.
    Only the within-corpus human/robot ratio is, and only that is quoted -- the same rule the
    optical-flow measure had to follow.

CPU only, nothing retrained.  sbatch code/voice_acoustics.sbatch
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import dct, rfft
from scipy.signal import medfilt, resample_poly

USER = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr")
ROOT = USER / "TribeHRI"
MARSEILLE_OPERATOR = USER / "Marseille_data" / "audio" / "separated" / "operator"
MARSEILLE_SRT = USER / "Marseille_data" / "transcriptions"
NE_OPERATOR = USER / "human-robot-neuroengage" / "_extracted" / "mono"
RUNS = ROOT / "outputs" / "separability" / "runs.csv"
DOSE = ROOT / "outputs" / "dose_response" / "per_subject.csv"
OUT = ROOT / "outputs" / "net_contrasts"

MARSEILLE_PATTERN = re.compile(
    r"^(?P<subject>sub-\d+)_(?P<run>run-\d+)_(?P<conv>conv-\d+)_"
    r"(?P<condition>human|robot)_operator\.wav$")
# Excluded upstream and excluded here, so the ratios describe the cohorts the accuracies
# come from: sub-44 entirely (corrupt video), sub-46 run-01 (half-length, padded).
NE_EXCLUDE_SUBJECTS = {"sub-44"}
NE_EXCLUDE_RUNS = {("sub-46", "run-01")}

SR = 16_000            # both corpora are resampled here before anything is measured
WIN = 1024             # 64 ms: long enough to hold two periods of a 60 Hz voice
HOP = 160              # 10 ms
BLOCK = 2048           # frames per FFT batch; a 10-minute run is 60k frames
F0_MIN, F0_MAX = 60.0, 400.0
NCCF_VOICED = 0.45     # normalised autocorrelation peak above which a frame counts as voiced
SPEECH_OVER_FLOOR_DB = 12.0    # frame energy this far above the file's noise floor is speech
MEL_BANDS = 40
MEL_LO, MEL_HI = 50.0, 7600.0
# Syllabic band for the envelope modulation spectrum. NOT from 1 Hz: below ~2 Hz the envelope
# is dominated by turn-taking -- who is holding the floor -- and the peak lands on the low edge
# in every file, which is a fact about conversation structure rather than about the voice.
MOD_LO, MOD_HI = 2.0, 12.0
N_MFCC = 12
PERMUTATIONS = 2000
SEED = 2026

# Quoted in the human/robot ratio table. Everything else is either an identity descriptor
# (a ratio of it is meaningless -- two voices differ in pitch, neither is "more") or a
# diagnostic.
VARIABILITY = ["f0_sd_st", "f0_range_st", "f0_delta_st", "f0_delta_med_st", "intensity_sd_db",
               "spectral_flux", "mfcc_total_var"]
IDENTITY = ["f0_median_st", "hnr_db", "spectral_centroid_hz", "spectral_tilt_db_oct"]
RHYTHM = ["mod_peak_hz", "mod_peak_ratio"]
DIAGNOSTIC = ["speech_fraction", "voiced_fraction", "noise_floor_db", "snr_db",
              "f0_jump_rate", "duration_s"]


# --------------------------------------------------------------------------------------
# signal processing
# --------------------------------------------------------------------------------------

def mel_filterbank(n_fft: int) -> np.ndarray:
    """Triangular mel bands over the rfft grid, area-normalised."""
    def to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    edges = to_hz(np.linspace(to_mel(MEL_LO), to_mel(MEL_HI), MEL_BANDS + 2))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)
    bank = np.zeros((MEL_BANDS, freqs.size), np.float32)
    for band in range(MEL_BANDS):
        lo, mid, hi = edges[band], edges[band + 1], edges[band + 2]
        rising = (freqs >= lo) & (freqs <= mid)
        falling = (freqs > mid) & (freqs <= hi)
        bank[band, rising] = (freqs[rising] - lo) / max(mid - lo, 1e-9)
        bank[band, falling] = (hi - freqs[falling]) / max(hi - mid, 1e-9)
        total = bank[band].sum()
        if total > 0:
            bank[band] /= total
    return bank


MELBANK = mel_filterbank(WIN)


def frame(signal: np.ndarray) -> np.ndarray:
    """Overlapping frames as a view; WIN samples every HOP."""
    count = 1 + (signal.size - WIN) // HOP
    if count <= 0:
        return np.zeros((0, WIN), np.float32)
    strides = (signal.strides[0] * HOP, signal.strides[0])
    return np.lib.stride_tricks.as_strided(signal, (count, WIN), strides)


def nccf_f0(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """F0 in Hz and the normalised autocorrelation peak, per frame.

    The peak doubles as the periodicity measure the HNR is read from, so both come out of
    one pass. Normalisation is the proper NCCF denominator -- energy of the two overlapping
    halves, from cumulative sums -- rather than the frame energy, which would make long lags
    look systematically weaker and bias every voice toward the octave above.
    """
    lag_min = int(np.floor(SR / F0_MAX))
    lag_max = int(np.ceil(SR / F0_MIN))
    centred = frames - frames.mean(axis=1, keepdims=True)

    n_fft = int(2 ** np.ceil(np.log2(2 * WIN)))
    spectrum = rfft(centred, n=n_fft, axis=1)
    acf = np.fft.irfft(spectrum * np.conj(spectrum), n=n_fft, axis=1)[:, :lag_max + 1]

    energy = np.concatenate(
        [np.zeros((frames.shape[0], 1), np.float64),
         np.cumsum(centred.astype(np.float64) ** 2, axis=1)], axis=1)
    total = energy[:, WIN][:, None]
    lags = np.arange(lag_min, lag_max + 1)
    # head = energy of x[0 : W-lag], tail = energy of x[lag : W]; their product normalises
    # the inner product of exactly those two stretches.
    head = energy[:, WIN - lags]
    tail = total - energy[:, lags]
    denominator = np.sqrt(np.maximum(head * tail, 1e-20))
    nccf = acf[:, lag_min:lag_max + 1] / denominator

    best = np.argmax(nccf, axis=1)
    rows = np.arange(frames.shape[0])
    peak = nccf[rows, best]

    # Parabolic interpolation around the peak; without it F0 is quantised to the lag grid,
    # which at 16 kHz is 0.6 semitones near 300 Hz and would fake a low F0 spread.
    left = nccf[rows, np.maximum(best - 1, 0)]
    right = nccf[rows, np.minimum(best + 1, nccf.shape[1] - 1)]
    denom = left - 2.0 * peak + right
    shift = np.where(np.abs(denom) > 1e-12, 0.5 * (left - right) / np.where(denom == 0, 1, denom), 0.0)
    shift = np.clip(shift, -0.5, 0.5)
    f0 = SR / (lag_min + best + shift)
    return f0.astype(np.float32), np.clip(peak, -1.0, 1.0).astype(np.float32)


def spectra(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log-mel spectrogram and the rfft power, per frame."""
    windowed = frames * np.hanning(WIN).astype(np.float32)
    power = np.abs(rfft(windowed, axis=1)) ** 2
    mel = power @ MELBANK.T
    return np.log(mel + 1e-10).astype(np.float32), power.astype(np.float32)


def pink_noise(count: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS pink noise. A common masker for both conditions: the point of the degradation
    arm is to equalise the masking LEVEL with the same masker on both sides, so that a residual
    difference cannot be the recording chain."""
    spectrum = rng.normal(size=count // 2 + 1) + 1j * rng.normal(size=count // 2 + 1)
    bins = np.arange(spectrum.size)
    spectrum[1:] /= np.sqrt(bins[1:])
    spectrum[0] = 0.0
    noise = np.fft.irfft(spectrum, n=count)
    return (noise / (noise.std() + 1e-12)).astype(np.float32)


def level_profile(signal: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Frame level in dB, the file's noise floor, and the speech mask it implies."""
    frames = frame(signal)
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    level_db = 20.0 * np.log10(rms + 1e-12)
    floor_db = float(np.percentile(level_db, 10))
    return level_db, floor_db, level_db > floor_db + SPEECH_OVER_FLOOR_DB


def degrade(signal: np.ndarray, target_snr_db: float, seed: int) -> tuple[np.ndarray, float]:
    """Add pink noise until the median speech frame sits `target_snr_db` above the floor.

    Returns the signal unchanged, with nan, when the file is already at or below the target --
    noise can only be added, so a file quieter than the target cannot be brought up to it and
    must be excluded rather than silently left undegraded.
    """
    level_db, floor_db, speech = level_profile(signal)
    if not speech.any():
        return signal, float("nan")
    speech_db = float(np.median(level_db[speech]))
    if speech_db - floor_db <= target_snr_db:
        return signal, float("nan")
    wanted_power = 10.0 ** ((speech_db - target_snr_db) / 10.0)
    have_power = 10.0 ** (floor_db / 10.0)
    added = np.sqrt(max(wanted_power - have_power, 0.0))
    rng = np.random.default_rng(seed)
    noisy = signal + added * pink_noise(signal.size, rng)
    return np.ascontiguousarray(noisy, dtype=np.float32), float(speech_db - floor_db)


def analyse(path: Path, target_snr_db: float | None = None) -> dict[str, float]:
    """Every descriptor for one waveform. Blocked so a ten-minute run fits in memory.

    With `target_snr_db`, descriptors are measured on a pink-noise-degraded copy while the
    speech mask, the noise floor and the speech/voiced fractions still come from the clean
    signal. Holding the frame selection fixed is the whole point: otherwise adding noise moves
    the VAD threshold and the two arms would be measuring different frames as well as different
    signals.
    """
    import soundfile as sf

    signal, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    if rate != SR:
        common = np.gcd(int(rate), SR)
        signal = resample_poly(signal, SR // common, int(rate) // common).astype(np.float32)
    signal = np.ascontiguousarray(signal - signal.mean(), dtype=np.float32)
    duration = signal.size / SR

    measured, original_snr = signal, float("nan")
    if target_snr_db is not None:
        measured, original_snr = degrade(signal, target_snr_db,
                                         seed=abs(hash(path.name)) % (2 ** 31))
        if not np.isfinite(original_snr):
            return {"duration_s": duration, "n_frames": 0.0, "degrade_skipped": 1.0}

    f0_parts, peak_parts, mel_parts, rms_parts, clean_rms_parts = [], [], [], [], []
    centroid_parts, tilt_parts = [], []
    freqs = np.fft.rfftfreq(WIN, 1.0 / SR)
    band = (freqs >= 100.0) & (freqs <= 7000.0)
    log_freq = np.log2(freqs[band] / 100.0)
    log_freq_centred = log_freq - log_freq.mean()
    tilt_scale = float((log_freq_centred ** 2).sum())

    for start in range(0, max(signal.size - WIN, 0) + 1, BLOCK * HOP):
        span = slice(start, start + (BLOCK - 1) * HOP + WIN)
        frames = frame(measured[span])
        if frames.shape[0] == 0:
            continue
        f0, peak = nccf_f0(frames)
        log_mel, power = spectra(frames)
        f0_parts.append(f0)
        peak_parts.append(peak)
        mel_parts.append(log_mel)
        rms_parts.append(np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)))
        clean = frame(signal[span]) if measured is not signal else frames
        clean_rms_parts.append(np.sqrt((clean.astype(np.float64) ** 2).mean(axis=1)))
        selected = power[:, band]
        weight = selected.sum(axis=1) + 1e-20
        centroid_parts.append((selected * freqs[band]).sum(axis=1) / weight)
        # Least-squares slope of level against log2 frequency: dB per octave.
        level = 10.0 * np.log10(selected + 1e-20)
        tilt_parts.append((level * log_freq_centred).sum(axis=1) / max(tilt_scale, 1e-9))

    if not f0_parts:
        return {"duration_s": duration, "n_frames": 0.0}

    f0 = np.concatenate(f0_parts)
    peak = np.concatenate(peak_parts)
    log_mel = np.concatenate(mel_parts)
    rms = np.concatenate(rms_parts)
    centroid = np.concatenate(centroid_parts)
    tilt = np.concatenate(tilt_parts)

    level_db = 20.0 * np.log10(rms + 1e-12)
    # The mask always comes from the clean signal, so the degraded arms measure the same frames.
    clean_level_db = 20.0 * np.log10(np.concatenate(clean_rms_parts) + 1e-12)
    floor_db = float(np.percentile(clean_level_db, 10))
    speech = clean_level_db > floor_db + SPEECH_OVER_FLOOR_DB
    voiced = speech & (peak >= NCCF_VOICED)
    result = {
        "duration_s": duration,
        "n_frames": float(f0.size),
        "speech_fraction": float(speech.mean()),
        "voiced_fraction": float(voiced.mean()),
        "noise_floor_db": floor_db,
        "snr_db": (float(np.median(clean_level_db[speech]) - floor_db)
                   if speech.any() else np.nan),
        "degrade_skipped": 0.0,
    }
    if voiced.sum() < 50 or speech.sum() < 50:
        return result | {key: np.nan for key in VARIABILITY + IDENTITY + RHYTHM}

    semitones = 12.0 * np.log2(f0 / 100.0)
    voiced_st = semitones[voiced]
    result["f0_median_st"] = float(np.median(voiced_st))
    result["f0_sd_st"] = float(np.std(voiced_st))
    result["f0_range_st"] = float(np.percentile(voiced_st, 95) - np.percentile(voiced_st, 5))
    # Rate of change, over frame pairs that are both voiced -- an F0 step across a voiceless
    # gap is a tracker artefact, not intonation.
    consecutive = voiced[:-1] & voiced[1:]
    steps = np.abs(np.diff(semitones))[consecutive]
    result["f0_delta_st"] = float(np.median(steps)) if steps.size else np.nan
    # Two diagnostics for the same quantity, because a raw frame-to-frame F0 difference cannot
    # tell lively intonation from a tracker losing the period. No voice changes pitch by three
    # semitones in 10 ms, so `f0_jump_rate` is octave and halving errors, and `f0_delta_med_st`
    # is the rate of change after a 5-frame median filter removes them. If the two conditions
    # differ on the raw measure but agree after filtering, the raw measure was tracking noise.
    result["f0_jump_rate"] = float((steps > 3.0).mean()) if steps.size else np.nan
    smoothed = np.copy(semitones)
    smoothed[voiced] = medfilt(semitones[voiced], kernel_size=5)
    smooth_steps = np.abs(np.diff(smoothed))[consecutive]
    result["f0_delta_med_st"] = float(np.median(smooth_steps)) if smooth_steps.size else np.nan

    clipped = np.clip(peak[voiced], 1e-4, 1.0 - 1e-4)
    result["hnr_db"] = float(np.median(10.0 * np.log10(clipped / (1.0 - clipped))))
    result["intensity_sd_db"] = float(np.std(level_db[speech]))
    result["spectral_centroid_hz"] = float(np.median(centroid[speech]))
    result["spectral_tilt_db_oct"] = float(np.median(tilt[speech]))

    # Spectral flux: cosine distance between consecutive speech frames' log-mel envelopes.
    # This is the audio analogue of the optical-flow measure -- how far the sound moves per
    # 10 ms, with the overall level and the speaker's average timbre divided out.
    pair = speech[:-1] & speech[1:]
    if pair.any():
        a = log_mel[:-1][pair]
        b = log_mel[1:][pair]
        a = a - a.mean(axis=1, keepdims=True)
        b = b - b.mean(axis=1, keepdims=True)
        cosine = ((a * b).sum(axis=1)
                  / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12))
        result["spectral_flux"] = float(np.mean(1.0 - cosine))
    else:
        result["spectral_flux"] = np.nan

    mfcc = dct(log_mel[speech], type=2, axis=1, norm="ortho")[:, 1:N_MFCC + 1]
    result["mfcc_total_var"] = float(mfcc.var(axis=0).sum())
    for index in range(N_MFCC):
        result[f"mfcc{index + 1}"] = float(mfcc[:, index].mean())

    # Modulation spectrum of the speech envelope, 1-16 Hz. The peak is the syllabic rate;
    # its height over the median is how metronomic the rhythm is.
    envelope = rms - rms.mean()
    if envelope.size >= 512:
        window = np.hanning(envelope.size)
        spectrum = np.abs(rfft(envelope * window)) ** 2
        rates = np.fft.rfftfreq(envelope.size, HOP / SR)
        keep = (rates >= MOD_LO) & (rates <= MOD_HI)
        if keep.sum() > 4:
            modulation = spectrum[keep]
            result["mod_peak_hz"] = float(rates[keep][int(np.argmax(modulation))])
            result["mod_peak_ratio"] = float(modulation.max() / (np.median(modulation) + 1e-20))
    result.setdefault("mod_peak_hz", np.nan)
    result.setdefault("mod_peak_ratio", np.nan)
    return result


# --------------------------------------------------------------------------------------
# file collection
# --------------------------------------------------------------------------------------

def marseille_files() -> list[tuple[str, str, str, Path]]:
    rows = []
    for path in sorted(MARSEILLE_OPERATOR.glob("*_operator.wav")):
        match = MARSEILLE_PATTERN.match(path.name)
        if match is None:
            continue
        rows.append((match["subject"], match["condition"],
                     f"{match['subject']}_{match['run']}_{match['conv']}", path))
    return rows


def ne_files() -> list[tuple[str, str, str, Path]]:
    """One row per NeuroEngage run, with the condition taken from the table the brain
    analyses are built on so the cells hold exactly the cohorts the accuracies come from."""
    runs = pd.read_csv(RUNS)
    runs = runs[(runs["corpus"] == "NeuroEngage") & (runs["modality"] == "audio_operator")]
    rows, missing = [], []
    for _, row in runs.iterrows():
        subject = str(row["subject"])
        run = re.search(r"(run-\d+)", str(row["run"])).group(1)
        if subject in NE_EXCLUDE_SUBJECTS or (subject, run) in NE_EXCLUDE_RUNS:
            continue
        path = NE_OPERATOR / f"{subject}_operator_{run}.wav"
        if not path.exists():
            missing.append(path.name)
            continue
        rows.append((subject, str(row["condition"]), f"{subject}_{run}", path))
    if missing:
        print(f"  NeuroEngage: {len(missing)} operator wavs missing, e.g. {missing[:3]}",
              flush=True)
    return rows


def _worker(item):
    subject, condition, run, path, target_snr = item
    try:
        values = analyse(path, target_snr)
    except Exception as exc:
        print(f"  {path.name}: {type(exc).__name__} {exc}", flush=True)
        return None
    return {"subject": subject, "condition": condition, "run": run,
            "file": path.name, **values}


def collect(corpus: str, workers: int, limit: int = 0,
            target_snr: float | None = None) -> pd.DataFrame:
    items = marseille_files() if corpus == "Marseille" else ne_files()
    if limit:
        # Smoke mode: a few files from each condition, enough to exercise every code path.
        chosen: dict[str, list] = defaultdict(list)
        for item in items:
            if len(chosen[item[1]]) < limit:
                chosen[item[1]].append(item)
        items = [i for group in chosen.values() for i in group]
    print(f"\n{corpus}: {len(items)} operator recordings"
          + (f", degraded to {target_snr:.0f} dB SNR" if target_snr is not None else ""),
          flush=True)
    rows = []
    items = [item + (target_snr,) for item in items]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, row in enumerate(pool.map(_worker, items), 1):
            if row is not None:
                rows.append(row)
            if index % 50 == 0:
                print(f"  {index}/{len(items)}", flush=True)
    frame_out = pd.DataFrame(rows)
    frame_out.insert(0, "corpus", corpus)
    return frame_out


# --------------------------------------------------------------------------------------
# analyses
# --------------------------------------------------------------------------------------

def per_subject(per_file: pd.DataFrame) -> pd.DataFrame:
    numeric = [c for c in per_file.columns
               if c not in {"corpus", "subject", "condition", "run", "file"}]
    return (per_file.groupby(["corpus", "subject", "condition"], as_index=False)[numeric]
            .mean())


def feature_columns(frame_in: pd.DataFrame) -> list[str]:
    """Descriptors usable as classifier features for this corpus.

    A column is dropped only if it is missing for more than 5% of the rows; below that the
    offending rows are dropped instead. Otherwise one unreadable recording would silently
    remove a whole descriptor from the analysis.
    """
    mfcc = [f"mfcc{i + 1}" for i in range(N_MFCC)]
    wanted = VARIABILITY + IDENTITY + RHYTHM + mfcc
    return [c for c in wanted
            if c in frame_in.columns and frame_in[c].isna().mean() <= 0.05]


def loso_auc(matrix: np.ndarray, labels: np.ndarray, subjects: np.ndarray) -> float:
    """Leave-one-subject-out logistic regression, scored as AUC over the held-out scores.

    Subject-level holdout, not file-level: in Marseille the same participant contributes both
    a human and a robot point, and holding out only one of them would let the model learn that
    participant's session and read the condition off it.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    scores = np.full(labels.size, np.nan)
    for subject in np.unique(subjects):
        test = subjects == subject
        train = ~test
        if len(np.unique(labels[train])) < 2:
            continue
        mean = matrix[train].mean(axis=0)
        sd = matrix[train].std(axis=0)
        sd[sd < 1e-9] = 1.0
        model = LogisticRegression(max_iter=5000, C=1.0)
        model.fit((matrix[train] - mean) / sd, labels[train])
        scores[test] = model.decision_function((matrix[test] - mean) / sd)
    usable = np.isfinite(scores)
    if len(np.unique(labels[usable])) < 2:
        return float("nan")
    return float(roc_auc_score(labels[usable], scores[usable]))


def distinctness(subject_level: pd.DataFrame, corpus: str, rng: np.random.Generator) -> dict:
    """Can condition be read off the raw acoustics, and how does that compare to chance?

    The permutation null shuffles the condition label. In Marseille the design is paired, so
    the label is swapped within participant -- shuffling across participants there would break
    the pairing the real classifier also cannot exploit and would give an optimistic null.
    """
    sub = subject_level[subject_level["corpus"] == corpus]
    columns = feature_columns(sub)
    sub = sub.dropna(subset=columns)
    matrix = sub[columns].to_numpy(float)
    labels = (sub["condition"].to_numpy() == "robot").astype(int)
    subjects = sub["subject"].to_numpy()
    paired = corpus == "Marseille"

    observed = loso_auc(matrix, labels, subjects)
    null = np.empty(PERMUTATIONS)
    for index in range(PERMUTATIONS):
        if paired:
            flip = {s: rng.integers(2) for s in np.unique(subjects)}
            shuffled = np.array([labels[i] ^ flip[subjects[i]] for i in range(labels.size)])
        else:
            order = rng.permutation(np.unique(subjects))
            mapping = dict(zip(np.unique(subjects), order))
            by_subject = {s: labels[subjects == s][0] for s in np.unique(subjects)}
            shuffled = np.array([by_subject[mapping[s]] for s in subjects])
        null[index] = loso_auc(matrix, shuffled, subjects)
    p = float((np.sum(null >= observed) + 1) / (PERMUTATIONS + 1))

    # Which part of the descriptor set carries it: who is speaking, or how they are speaking.
    # "pitch only" is the control that matters. The robot's audio reaches the recording at a
    # much higher SNR than a confederate speaking into a room mic, and level, noise floor and
    # spectral tilt all inherit that, so a classifier given the full set could in principle be
    # reading the recording chain. F0 is a property of the voice and is the most
    # noise-robust descriptor here; if the separation survives on pitch alone it is not a
    # chain artefact.
    families = {
        "all": columns,
        "timbre only": [c for c in columns if c in IDENTITY or c.startswith("mfcc")],
        "prosody only": [c for c in columns if c in VARIABILITY + RHYTHM],
        "pitch only": [c for c in columns if c.startswith("f0_")],
    }
    by_family = {}
    for name, cols in families.items():
        if not cols:
            continue
        by_family[name] = loso_auc(sub[cols].to_numpy(float), labels, subjects)
    return {"corpus": corpus, "n_subjects": int(len(np.unique(subjects))),
            "n_points": int(labels.size), "auc": observed, "p_perm": p,
            "null_mean": float(null.mean()), "null_p95": float(np.percentile(null, 95)),
            **{f"auc_{k.replace(' ', '_')}": v for k, v in by_family.items()}}


def ratio_table(subject_level: pd.DataFrame, corpus: str) -> pd.DataFrame:
    """Human/robot per descriptor: paired inside Marseille, unpaired in NeuroEngage."""
    sub = subject_level[subject_level["corpus"] == corpus]
    rows = []
    for column in VARIABILITY + IDENTITY + RHYTHM + DIAGNOSTIC:
        if column not in sub.columns:
            continue
        wide = sub.pivot_table(index="subject", columns="condition", values=column)
        human = sub[sub["condition"] == "human"][column].dropna()
        robot = sub[sub["condition"] == "robot"][column].dropna()
        if human.empty or robot.empty:
            continue
        row = {"corpus": corpus, "measure": column,
               "human_mean": float(human.mean()), "robot_mean": float(robot.mean()),
               "ratio": float(human.mean() / robot.mean()) if robot.mean() != 0 else np.nan,
               "n_human": int(human.size), "n_robot": int(robot.size)}
        if corpus == "Marseille" and {"human", "robot"}.issubset(wide.columns):
            both = wide.dropna(subset=["human", "robot"])
            difference = both["human"] - both["robot"]
            t, p = stats.ttest_rel(both["human"], both["robot"])
            row |= {"paired_median_ratio": float((both["human"] / both["robot"]).median()),
                    "n_human_higher": int((difference > 0).sum()), "n_paired": int(len(both)),
                    "t": float(t), "p": float(p),
                    "d": float(difference.mean() / difference.std(ddof=1))}
        else:
            t, p = stats.ttest_ind(human, robot, equal_var=False)
            pooled = np.sqrt((human.var(ddof=1) + robot.var(ddof=1)) / 2)
            row |= {"t": float(t), "p": float(p),
                    "d": float((human.mean() - robot.mean()) / pooled) if pooled else np.nan}
        rows.append(row)
    return pd.DataFrame(rows)


def snr_confound(subject_level: pd.DataFrame, corpus: str) -> pd.DataFrame:
    """Does a participant's SNR gap predict their variability gap?

    Marseille's robot voice arrives ~16 dB cleaner than a confederate on a room mic, and
    additive noise mechanically compresses every one of these measures: it fills spectral
    valleys, so consecutive log-mel frames look more alike (flux down) and the log-mel variance
    shrinks (mfcc_total_var down); it raises the floor under quiet frames, so the dB range
    narrows (intensity_sd down). All three of those are exactly the direction in which
    Marseille's HUMAN partner scores lower. If the effect is the chain rather than the voice,
    the participants with the larger SNR gap should also be the participants with the larger
    apparent variability gap. This is the cheap version of that test; the degradation arm
    (--target-snr) is the decisive one.
    """
    sub = subject_level[subject_level["corpus"] == corpus]
    snr = sub.pivot_table(index="subject", columns="condition", values="snr_db")
    if not {"human", "robot"}.issubset(snr.columns):
        return pd.DataFrame()
    snr_gap = (snr["human"] - snr["robot"]).dropna()
    rows = []
    for column in VARIABILITY:
        if column not in sub.columns:
            continue
        wide = sub.pivot_table(index="subject", columns="condition", values=column)
        both = wide.dropna(subset=["human", "robot"])
        both = both[(both["human"] > 0) & (both["robot"] > 0)]
        gap = np.log(both["human"] / both["robot"])
        shared = sorted(set(gap.index) & set(snr_gap.index))
        if len(shared) < 8:
            continue
        r, p = stats.pearsonr(snr_gap.loc[shared], gap.loc[shared])
        rows.append({"corpus": corpus, "measure": column, "n": len(shared),
                     "r_with_snr_gap": float(r), "p": float(p)})
    return pd.DataFrame(rows)


def dose_response(subject_level: pd.DataFrame) -> pd.DataFrame:
    """Marseille only: does a participant's own voice gap predict their own transfer cost?

    The embedding-based voice gap could not be tested this way -- its between-subject sd is
    0.047, consistent precisely because it barely varies. If the raw measures have real spread
    this dimension becomes testable for the first time; if they do not, that is the same
    negative and should be reported as one, with the spread.
    """
    cost = pd.read_csv(DOSE)
    cost = cost[cost["modality"] == "audio_operator"].set_index("subject")["transfer_cost"]
    sub = subject_level[subject_level["corpus"] == "Marseille"]
    rows = []
    # Ratio-scale measures only. f0_median_st and spectral_tilt_db_oct are interval-scale --
    # semitones re 100 Hz and dB per octave both go negative -- so a log ratio of them is not
    # defined, and filtering to the positive cases would quietly change which participants the
    # correlation is computed over rather than report a number about all of them.
    ratio_scale = [c for c in VARIABILITY + IDENTITY + RHYTHM
                   if c not in {"f0_median_st", "spectral_tilt_db_oct"}]
    for column in ratio_scale:
        if column not in sub.columns:
            continue
        wide = sub.pivot_table(index="subject", columns="condition", values=column)
        if not {"human", "robot"}.issubset(wide.columns):
            continue
        both = wide.dropna(subset=["human", "robot"])
        both = both[(both["human"] > 0) & (both["robot"] > 0)]
        gap = np.log(both["human"] / both["robot"])
        shared = sorted(set(gap.index) & set(cost.index))
        if len(shared) < 8:
            continue
        r, p = stats.pearsonr(gap.loc[shared], cost.loc[shared])
        rho, p_rho = stats.spearmanr(gap.loc[shared], cost.loc[shared])
        rows.append({"measure": column, "n": len(shared), "gap_sd": float(gap.loc[shared].std()),
                     "r": float(r), "p": float(p), "rho": float(rho), "p_rho": float(p_rho)})
    table = pd.DataFrame(rows)
    # This is a search over a descriptor set, not one planned test, so the uncorrected p is
    # not the number to quote. Holm across the measures actually tested.
    if not table.empty:
        order = np.argsort(table["p"].to_numpy())
        holm = np.empty(len(table))
        running = 0.0
        for rank, index in enumerate(order):
            running = max(running, (len(table) - rank) * table["p"].iloc[index])
            holm[index] = min(running, 1.0)
        table["p_holm"] = holm
    return table


# --------------------------------------------------------------------------------------
# channel-assignment validity check (Marseille)
# --------------------------------------------------------------------------------------

SRT_TIME = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")


def srt_intervals(path: Path) -> list[tuple[float, float]]:
    def seconds(h, m, s, ms):
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0
    return [(seconds(*m.groups()[:4]), seconds(*m.groups()[4:]))
            for m in SRT_TIME.finditer(path.read_text(errors="ignore"))]


def _channel_worker(item):
    """AUC of this track's frame energy against the OPERATOR's transcribed intervals.

    `build_separated_audio.py` verified right-channel-is-operator on human-human conversations
    only and says in its docstring that human-robot was never checked. If the robot condition's
    channels are swapped, the track we are calling "the robot's voice" is the participant's,
    and this AUC drops toward or below chance in exactly those files.
    """
    import soundfile as sf
    from sklearn.metrics import roc_auc_score

    subject, condition, run, path = item
    srt = MARSEILLE_SRT / f"{path.stem}.srt"
    if not srt.exists():
        return None
    spans = srt_intervals(srt)
    if not spans:
        return None
    signal, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    step = int(round(0.05 * rate))
    count = signal.size // step
    if count < 20:
        return None
    energy = (signal[:count * step].reshape(count, step) ** 2).mean(axis=1)
    level = 10.0 * np.log10(energy + 1e-12)
    centres = (np.arange(count) + 0.5) * step / rate
    inside = np.zeros(count, bool)
    for lo, hi in spans:
        inside |= (centres >= lo) & (centres <= hi)
    if inside.all() or not inside.any():
        return None
    return {"subject": subject, "condition": condition, "run": run,
            "auc": float(roc_auc_score(inside, level)),
            "srt_coverage": float(inside.mean())}


def check_channels(workers: int, limit: int = 0) -> pd.DataFrame:
    items = marseille_files()
    if limit:
        chosen: dict[str, list] = defaultdict(list)
        for item in items:
            if len(chosen[item[1]]) < limit:
                chosen[item[1]].append(item)
        items = [i for group in chosen.values() for i in group]
    print(f"\nChannel-assignment check: {len(items)} Marseille conversations", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(_channel_worker, items):
            if row is not None:
                rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------

def report(per_file: pd.DataFrame, subject_level: pd.DataFrame, channels: pd.DataFrame | None):
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    per_file.to_csv(OUT / "voice_acoustics_per_file.csv", index=False)
    subject_level.to_csv(OUT / "voice_acoustics_per_subject.csv", index=False)

    print("\n" + "=" * 78)
    print("IS THE ROBOT'S VOICE A DIFFERENT VOICE?  Leave-one-subject-out AUC, raw waveform")
    print("=" * 78)
    distinct = pd.DataFrame([distinctness(subject_level, corpus, rng)
                             for corpus in ("Marseille", "NeuroEngage")])
    distinct.to_csv(OUT / "voice_distinctness.csv", index=False)
    for _, row in distinct.iterrows():
        print(f"\n{row['corpus']}: AUC {row['auc']:.3f}  (permutation p {row['p_perm']:.4f}, "
              f"null mean {row['null_mean']:.3f}, null p95 {row['null_p95']:.3f})")
        print(f"  n = {row['n_points']} condition points from {row['n_subjects']} subjects")
        for family in ("timbre_only", "prosody_only", "pitch_only"):
            key = f"auc_{family}"
            if key in row and np.isfinite(row[key]):
                print(f"  {family.replace('_', ' '):14s} AUC {row[key]:.3f}")

    print("\n" + "=" * 78)
    print("HOW MUCH DOES THE PARTNER'S VOICE SUPPLY?  human / robot, per descriptor")
    print("=" * 78)
    ratios = pd.concat([ratio_table(subject_level, c) for c in ("Marseille", "NeuroEngage")],
                       ignore_index=True)
    ratios.to_csv(OUT / "voice_ratios.csv", index=False)
    for corpus in ("Marseille", "NeuroEngage"):
        print(f"\n{corpus}")
        sub = ratios[ratios["corpus"] == corpus]
        for _, row in sub.iterrows():
            tail = ""
            if "n_human_higher" in row and pd.notna(row.get("n_human_higher")):
                tail = (f"  paired {row['paired_median_ratio']:.2f}x  "
                        f"{int(row['n_human_higher'])}/{int(row['n_paired'])} human higher")
            print(f"  {row['measure']:22s} human {row['human_mean']:9.3f}  "
                  f"robot {row['robot_mean']:9.3f}  ratio {row['ratio']:6.2f}x  "
                  f"d {row['d']:+5.2f}  p {row['p']:.2e}{tail}")

    print("\n" + "=" * 78)
    print("CONFOUND: is the variability gap really an SNR gap?")
    print("=" * 78)
    confound = pd.concat([snr_confound(subject_level, c)
                          for c in ("Marseille", "NeuroEngage")], ignore_index=True)
    if not confound.empty:
        confound.to_csv(OUT / "voice_snr_confound.csv", index=False)
        for corpus in ("Marseille", "NeuroEngage"):
            rows = confound[confound["corpus"] == corpus]
            if rows.empty:
                continue
            print(f"\n{corpus}: correlation of the per-participant SNR gap with the gap in")
            for _, row in rows.iterrows():
                print(f"  {row['measure']:22s} r {row['r_with_snr_gap']:+.3f}  "
                      f"p {row['p']:.4f}  n {int(row['n'])}")

    print("\n" + "=" * 78)
    print("DOSE-RESPONSE (Marseille): per-participant voice gap vs transfer cost")
    print("=" * 78)
    dose = dose_response(subject_level)
    dose.to_csv(OUT / "voice_dose_response.csv", index=False)
    for _, row in dose.iterrows():
        print(f"  {row['measure']:22s} gap sd {row['gap_sd']:.3f}  "
              f"r {row['r']:+.3f} (p {row['p']:.3f}, Holm {row['p_holm']:.3f})  "
              f"rho {row['rho']:+.3f} (p {row['p_rho']:.3f})  n {int(row['n'])}")

    if channels is not None and not channels.empty:
        channels.to_csv(OUT / "voice_channel_check.csv", index=False)
        print("\n" + "=" * 78)
        print("VALIDITY: does the Marseille operator track follow the operator's SRT?")
        print("=" * 78)
        for condition, group in channels.groupby("condition"):
            below = int((group["auc"] < 0.5).sum())
            print(f"  {condition:6s} n {len(group):4d}  median AUC {group['auc'].median():.3f}  "
                  f"mean {group['auc'].mean():.3f}  below chance {below}  "
                  f"SRT coverage {group['srt_coverage'].mean():.2f}")

    print("\n" + "=" * 78)
    print("Reference: Wav2Vec-BERT temporal-variance ratio for the same channel")
    print("=" * 78)
    runs = pd.read_csv(RUNS)
    runs = runs[runs["modality"] == "audio_operator"]
    means = runs.groupby(["corpus", "condition"])["temporal_variance"].mean()
    for corpus in ("Marseille", "NeuroEngage"):
        if (corpus, "human") in means and (corpus, "robot") in means:
            print(f"  {corpus:12s} {means[(corpus, 'human')] / means[(corpus, 'robot')]:.2f}x")

    print(f"\nwrote {OUT / 'voice_acoustics_per_file.csv'} and four summary tables")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--check-channels", action="store_true",
                        help="also score the Marseille operator track against operator SRTs")
    parser.add_argument("--reuse", action="store_true",
                        help="skip extraction and re-report from the saved per-file CSV")
    parser.add_argument("--limit", type=int, default=0,
                        help="smoke test: at most N recordings per condition per corpus")
    parser.add_argument("--target-snr", type=float, default=None,
                        help="degrade every recording to this speech-to-floor ratio in dB "
                             "before measuring, so the two conditions are compared at a "
                             "common masking level; outputs get a _snr<N> suffix")
    args = parser.parse_args()

    global OUT
    if args.target_snr is not None:
        OUT = OUT / f"voice_snr{int(args.target_snr)}"

    if args.limit:
        # A smoke run must not overwrite the real tables, and 2000 permutations on 6 points
        # would only waste the node.
        global PERMUTATIONS
        PERMUTATIONS = 20
        OUT = OUT / "voice_smoke"

    if args.reuse:
        per_file = pd.read_csv(OUT / "voice_acoustics_per_file.csv")
    else:
        per_file = pd.concat(
            [collect("Marseille", args.workers, args.limit, args.target_snr),
             collect("NeuroEngage", args.workers, args.limit, args.target_snr)],
            ignore_index=True)
    channels = check_channels(args.workers, args.limit) if args.check_channels else None
    report(per_file, per_subject(per_file), channels)


if __name__ == "__main__":
    main()
