from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import load_config
from .data import RunKey, fd_valid, feature_path, read_parquet_matrix, resolve_path, speaker_state_transitions, speaker_states
from .linear_ridge import _load_split
from .metrics import STATE16_NAMES, STATE_NAMES, evaluate_prediction, state_contrast_map, state_mask, state_vertex_maps, write_eval_rows


FEATURE_SHAPES = {
    "text": (2, 3072),
    "audio": (2, 1024),
    "audio_operator": (2, 1024),
    "audio_participant": (2, 1024),
    "video": (2, 1408),
}

def _dual_audio_widths(model_modalities: list[str], hidden: int) -> dict[str, int]:
    # Splits hidden evenly across modality "groups" -- each non-audio modality is
    # its own group, and the two audio streams together form one more group (so
    # a text+video+dual-audio model gets three 384-wide groups, matching the
    # original hardcoded widths; dropping a modality just widens the remaining
    # groups instead of leaving the projector-width sum short of hidden).
    audio_names = {"audio_operator", "audio_participant"}
    non_audio = [name for name in model_modalities if name not in audio_names]
    n_groups = len(non_audio) + 1
    share = hidden // n_groups
    widths = {name: share for name in non_audio}
    widths["audio_operator"] = share // 2
    widths["audio_participant"] = share - widths["audio_operator"]
    return widths

MODEL_MODALITY = {"text_without_tags": "text"}

DEFAULT_BRAIN_CONFIG = {
    "low_rank_head": 2048,
    "hidden": 1152,
    "extractor_aggregation": "cat",
    "layer_aggregation": "cat",
    "combiner": None,
    "encoder": {"depth": 8},
    "subject_layers": {"subject_dropout": 0.1},
    "subject_embedding": False,
    "modality_dropout": 0.3,
}


@dataclass(frozen=True)
class NeuralRun:
    key: RunKey
    y: np.ndarray
    states: np.ndarray
    state16: np.ndarray
    features: dict[str, np.ndarray]
    n_timepoints: int
    # Per-TR FD validity (True = trustworthy). All-True for datasets without an
    # fd_mask (baseline); brain_denoised carries the real mask.
    valid: np.ndarray = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Window:
    run_index: int
    start: int


def _speaker_state_classes(config: dict[str, Any]) -> int:
    classes = int(config["tribe"].get("speaker_state_classes", len(STATE_NAMES)))
    if classes not in {len(STATE_NAMES), len(STATE16_NAMES)}:
        raise ValueError(f"speaker_state_classes must be 4 or 16, got {classes}")
    return classes


def _condition(config: dict[str, Any], name: str) -> dict[str, Any]:
    for item in config["tribe"]["finetune_conditions"]:
        if item["name"] == name:
            return dict(item)
    if config["tribe"]["best_architecture"]["name"] == name:
        return dict(config["tribe"]["best_architecture"])
    raise KeyError(f"Unknown TRIBE condition {name!r}")


def _model_name(modality: str) -> str:
    return MODEL_MODALITY.get(modality, modality)


def _split_file(config: dict[str, Any], dataset: str, split_name: str | None) -> Path:
    if split_name is None:
        # Optional config-driven override for datasets beyond the original two (e.g.
        # TribeHRI's marseille_robot/neuroengage_robot arms, whose default split isn't
        # expressible by the dialog2brain/marseille prefix rule below). Additive: paper.yaml
        # never sets splits.dataset_defaults, so this dict is always empty there and the
        # legacy behavior for dialog2brain*/marseille* is byte-for-byte unchanged.
        overrides = config.get("splits", {}).get("dataset_defaults", {})
        if dataset in overrides:
            split_name = overrides[dataset]
        else:
            # dialog2brain_denoised reuses the dialog2brain folds (same run stems); only
            # Marseille has its own split.
            split_name = "dialog2brain_tribe_10fold" if dataset.startswith("dialog2brain") else "marseille_transfer_10fold"
    return resolve_path(config, config["splits"]["output_dir"]) / f"{split_name}.json"


def _load_network_ids(config: dict[str, Any]) -> np.ndarray | None:
    raw = config.get("paths", {}).get("yeo17_network_ids")
    if not raw:
        return None
    path = resolve_path(config, raw)
    return np.load(path) if path.exists() else None


def _parquet_shape(path: Path) -> tuple[int, int]:
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(path).metadata
    columns = meta.num_columns - (1 if "time" in pq.ParquetFile(path).schema.names else 0)
    return meta.num_rows, columns


def _dry_run_summary(config: dict[str, Any], dataset: str, split: dict[str, list[RunKey]], modalities: list[str], model_modalities: list[str]) -> dict[str, Any]:
    sample = next(iter(split["train"] or split["validation"] or split["test"]))
    shapes = {"brain": _parquet_shape(feature_path(config, dataset, sample, "brain"))}
    for modality in modalities:
        shapes[modality] = _parquet_shape(feature_path(config, dataset, sample, modality))
    return {
        "dataset": dataset,
        "modalities": modalities,
        "model_modalities": model_modalities,
        "sample_run": sample.id,
        "split_runs": {name: len(keys) for name, keys in split.items()},
        "subjects": len({key.subject for keys in split.values() for key in keys}),
        "sample_shapes": shapes,
    }


# Feature transforms split a channel into the part that identifies the partner and the part
# that carries what they supplied moment to moment:
#
#   static    every timepoint replaced by the run's mean -- identity kept, variation removed
#   residual  that mean subtracted -- variation kept, identity removed
#
# The two partition the channel exactly (static + residual == the original), so a transfer
# effect that survives one and not the other localises to that component. This is what turns
# "the robot supplies less" from a correlation across two corpora into a manipulation inside
# one.
#
# Declared per DATASET arm rather than per condition, for two reasons. "Which bytes does this
# dataset present" is already a dataset-level concern here (modality_dirs does exactly that),
# and resolving it per dataset makes train and eval independent -- which is what a transfer
# arm needs, since its train_dataset and eval_dataset are different rows and a 2x2 has to be
# able to train on transformed data and score on untransformed, or the reverse.
#   residual_rescaled  the residual, scaled back to the untransformed run's RMS
#
# The third exists because the plain residual is not a fair test for every channel. The video
# embedding is 99.9% mean offset, so its residual is ~30x smaller in RMS than anything the
# projector was trained on; a failure there would be an input-scale artifact and its null
# would say nothing about richness. Rescaling restores the amplitude the model expects while
# removing only the mean DIRECTION, which is the thing under test. Audio and text are 71-86%
# dynamic, so for them the rescale is nearly a no-op and the two residual variants should
# agree -- which is itself the check that the rescale is not doing something of its own.
#   circular_shift  the whole run rotated in time by a per-run offset of 1/3 to 2/3 of its
#                   length, the same fraction for every modality of that run. Feature
#                   statistics, autocorrelation and cross-modal alignment are kept; only the
#                   alignment to the brain is broken. A null control for "the features carry
#                   stimulus information": a model trained and scored on shifted features can
#                   still learn the task schedule from window position, nothing else.
FEATURE_TRANSFORMS = ("static", "residual", "residual_rescaled", "circular_shift")


def _circular_shift_fraction(run_id: str) -> float:
    import hashlib
    digest = hashlib.sha256(f"circular_shift:{run_id}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    return 1.0 / 3.0 + u / 3.0

# One line per (dataset, modality, transform) actually applied. A config key that silently
# fails to bind would make an ablation look like a null result, which is this design's main
# exposure -- so the log is the evidence that the arm did what its name says.
_TRANSFORMS_ANNOUNCED: set[tuple[str, str, str]] = set()


def _feature_transform(config: dict[str, Any], dataset: str, source: str) -> str | None:
    spec = config.get("datasets", {}).get(dataset) or {}
    transform = (spec.get("feature_transforms") or {}).get(source)
    if transform is not None and transform not in FEATURE_TRANSFORMS:
        raise ValueError(
            f"dataset {dataset!r}, modality {source!r}: unknown feature_transform "
            f"{transform!r}; expected one of {FEATURE_TRANSFORMS}"
        )
    return transform


def _apply_feature_transform(values: np.ndarray, transform: str, dataset: str, source: str, run_id: str | None = None) -> np.ndarray:
    """Decompose a (T, layers, dim) run into its temporal mean or its residual.

    Asserts the defining property of whichever half was asked for. The transform happens at
    load time and leaves nothing on disk to inspect, so this assertion is the only thing
    standing between a mis-wired config and a null result that looks like evidence.
    """
    if transform == "circular_shift":
        if run_id is None:
            raise AssertionError(f"{dataset}/{source}: circular_shift needs the run id")
        shift = int(round(_circular_shift_fraction(run_id) * values.shape[0]))
        if not (0 < shift < values.shape[0]):
            raise AssertionError(f"{dataset}/{source}: circular_shift offset {shift} for length {values.shape[0]}")
        out = np.roll(values, shift, axis=0)
        stamp = (dataset, source, transform)
        if stamp not in _TRANSFORMS_ANNOUNCED:
            _TRANSFORMS_ANNOUNCED.add(stamp)
            print(f"  feature_transform: {dataset}/{source} -> {transform} "
                  f"(shape {values.shape}, first run {run_id} shifted {shift} rows)", flush=True)
        return out.astype(values.dtype, copy=False)
    mean = values.mean(axis=0, keepdims=True)
    if transform == "static":
        out = np.repeat(mean, values.shape[0], axis=0)
        leaked = float(out.var(axis=0).mean())
        if leaked > 1e-8:
            raise AssertionError(f"{dataset}/{source}: static transform left variance {leaked:g}")
    else:
        out = values - mean
        leaked = float(np.abs(out.mean(axis=0)).max())
        if leaked > 1e-4:
            raise AssertionError(f"{dataset}/{source}: residual transform left mean {leaked:g}")
        if transform == "residual_rescaled":
            # One scalar per run, so the direction and relative timing of the variation are
            # untouched and only the overall amplitude is restored. Guarded because a
            # degenerate run (the padding defect that started all this) would divide by ~0.
            src_rms = float(np.sqrt((values.astype(np.float64) ** 2).mean()))
            res_rms = float(np.sqrt((out.astype(np.float64) ** 2).mean()))
            if res_rms <= 1e-12:
                raise AssertionError(
                    f"{dataset}/{source}: residual is all but empty (RMS {res_rms:g}) -- "
                    "this run carries no temporal variation and cannot be rescaled")
            # One scalar cannot reintroduce the mean direction: it is exactly zero after
            # centring and stays zero under any multiplication. The assertion above therefore
            # still holds, and this only restores amplitude.
            scale = src_rms / res_rms
            out = out * scale
            leaked = scale  # what the log line reports for this branch: the factor applied
    stamp = (dataset, source, transform)
    if stamp not in _TRANSFORMS_ANNOUNCED:
        _TRANSFORMS_ANNOUNCED.add(stamp)
        print(f"  feature_transform: {dataset}/{source} -> {transform} "
              f"(shape {values.shape}, check {leaked:.3g})", flush=True)
    return out.astype(values.dtype, copy=False)


def _read_feature(config: dict[str, Any], dataset: str, key: RunKey, source: str) -> tuple[str, np.ndarray]:
    model_name = _model_name(source)
    values = read_parquet_matrix(feature_path(config, dataset, key, source))
    layers, dim = FEATURE_SHAPES[model_name]
    expected = layers * dim
    if values.shape[1] != expected:
        raise ValueError(f"{key.id}/{source}: got {values.shape[1]} columns, expected {expected}")
    values = values.reshape(values.shape[0], layers, dim)
    # Applied here, on the whole run, and deliberately not in WindowDataset.__getitem__: the
    # window mean is not the run mean (window_trs is 100 against Marseille's 120 rows), so
    # transforming per window would remove a different quantity for every window and leave
    # the two halves no longer summing to the original.
    transform = _feature_transform(config, dataset, source)
    if transform is not None:
        values = _apply_feature_transform(values, transform, dataset, source, run_id=key.id)
    return model_name, values


def load_runs(config: dict[str, Any], dataset: str, keys: list[RunKey], modalities: list[str]) -> list[NeuralRun]:
    runs = []
    for key in keys:
        y = read_parquet_matrix(feature_path(config, dataset, key, "brain"))
        features: dict[str, np.ndarray] = {}
        for source in modalities:
            name, values = _read_feature(config, dataset, key, source)
            if name in features:
                raise ValueError(f"Condition maps multiple sources to model modality {name!r}")
            features[name] = values
        if features:
            # Every clean dataset/modality combination shares one consistent per-run row
            # count (e.g. marseille_human: text/audio/video all exactly 120, matching the
            # fixed 2Hz x 60.2s export grid) -- but marseille_robot's video export yields a
            # shorter, run-varying row count instead (measured: 107-117 vs. text/audio's
            # constant 120 for the same runs), which crashes collate's torch.stack once two
            # runs with different video lengths land in the same batch. Zero-pad any feature
            # short of this run's longest feature up to match, restoring the invariant every
            # other combination already satisfies. No-op wherever features already agree.
            target_len = max(len(values) for values in features.values())
            for name, values in features.items():
                if len(values) < target_len:
                    features[name] = np.pad(values, ((0, target_len - len(values)), (0, 0), (0, 0)))
        states = speaker_states(config, dataset, key, len(y))
        state16 = speaker_state_transitions(config, dataset, key, len(y))
        valid = fd_valid(config, dataset, key, len(y))
        if valid is None:
            valid = np.ones(len(y), dtype=bool)
        runs.append(NeuralRun(key=key, y=y, states=states, state16=state16, features=features, n_timepoints=len(y), valid=valid))
    return runs


def _pad_runs(runs: list[NeuralRun], duration: int) -> list[NeuralRun]:
    padded = []
    for run in runs:
        if len(run.y) >= duration:
            padded.append(run)
            continue
        missing = duration - len(run.y)
        y = np.pad(run.y, ((0, missing), (0, 0)))
        states = np.pad(run.states, (0, missing))
        state16 = np.pad(run.state16, (0, missing))
        valid = np.pad(run.valid, (0, missing))  # padded TRs -> invalid (False)
        features = {}
        for name, values in run.features.items():
            target = max(len(values), int(np.ceil(duration * len(values) / max(len(run.y), 1))))
            features[name] = np.pad(values, ((0, target - len(values)), (0, 0), (0, 0)))
        padded.append(NeuralRun(key=run.key, y=y, states=states, state16=state16, features=features, n_timepoints=run.n_timepoints, valid=valid))
    return padded


def make_windows(runs: list[NeuralRun], duration: int, stride: int) -> list[Window]:
    windows = []
    for run_index, run in enumerate(runs):
        final = max(0, len(run.y) - duration)
        starts = list(range(0, final + 1, stride)) or [0]
        if starts[-1] != final:
            starts.append(final)
        windows.extend(Window(run_index, start) for start in starts)
    return windows


class WindowDataset(Dataset):
    def __init__(self, runs: list[NeuralRun], windows: list[Window], subjects: dict[str, int], duration: int, jitter: int = 0) -> None:
        self.runs = runs
        self.windows = windows
        self.subjects = subjects
        self.duration = duration
        self.jitter = jitter

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        ref = self.windows[index]
        run = self.runs[ref.run_index]
        start = ref.start
        if self.jitter:
            start = min(max(0, start + random.randint(-self.jitter, self.jitter)), max(0, len(run.y) - self.duration))
        stop = start + self.duration
        item: dict[str, Any] = {
            "fmri": torch.from_numpy(run.y[start:stop].T.copy()),
            "state_ids": torch.from_numpy(run.states[start:stop].copy()).long(),
            "state16_ids": torch.from_numpy(run.state16[start:stop].copy()).long(),
            "valid_ids": torch.from_numpy(run.valid[start:stop].copy()).bool(),
            "subject_id": torch.tensor(self.subjects[run.key.subject], dtype=torch.long),
            "run_index": torch.tensor(ref.run_index),
            "start": torch.tensor(start),
        }
        for name, values in run.features.items():
            ratio = len(values) / max(len(run.y), 1)
            target_rows = max(1, int(round(self.duration * ratio)))
            f_start = int(round(start * ratio))
            f_stop = min(f_start + target_rows, len(values))
            window = values[f_start:f_stop]
            if len(window) < target_rows:
                window = np.pad(window, ((0, target_rows - len(window)), (0, 0), (0, 0)))
            item[name] = torch.from_numpy(np.moveaxis(window[:target_rows], 0, -1).copy())
        return item


def collate(batch: list[dict[str, Any]]) -> Any:
    from neuralset.dataloader import SegmentData
    from neuralset.segments import Segment

    data = {key: torch.stack([item[key] for item in batch]) for key in batch[0] if key not in {"run_index", "start"}}
    segments = [Segment(start=float(item["start"]), duration=float(item["fmri"].shape[-1]), timeline=str(int(item["run_index"]))) for item in batch]
    return SegmentData(segments=segments, data=data)


def _project_modality(model: nn.Module, batch: Any, modality: str, width: int, reference: torch.Tensor) -> torch.Tensor:
    batch_size, timesteps = reference.shape[0], reference.shape[-1]
    if modality not in batch.data:
        return torch.zeros(batch_size, timesteps, width, device=reference.device)
    data = batch.data[modality].float()
    if data.ndim == 3:
        data = data.unsqueeze(1)
    if model.config.layer_aggregation == "mean":
        data = data.mean(1)
    else:
        data = data.flatten(1, 2)
    data = model.projectors[modality](data.transpose(1, 2))
    if model.config.modality_dropout > 0 and model.training:
        mask = torch.rand(batch_size, device=data.device) < model.config.modality_dropout
        data[mask] = 0
    return data


def apply_audio_projection_adapter(model: nn.Module, widths: dict[str, int], pretrained_audio_width: int) -> None:
    audio_modalities = [name for name in ("audio_operator", "audio_participant") if name in model.feature_dims]
    if len(audio_modalities) != 2:
        raise ValueError("Audio projection adapter requires both audio streams")
    if sum(widths.values()) != model.config.hidden:
        raise ValueError(f"Projector widths must sum to hidden={model.config.hidden}")
    projectors = nn.ModuleDict()
    for modality, (layers, dim) in model.feature_dims.items():
        input_dim = layers * dim if model.config.layer_aggregation == "cat" else dim
        output_dim = pretrained_audio_width if modality in audio_modalities else widths[modality]
        projectors[modality] = model.config.projector.build(input_dim, output_dim)
    model.projectors = projectors
    model.audio_merge = nn.Linear(pretrained_audio_width * len(audio_modalities), sum(widths[name] for name in audio_modalities))
    model.combiner = nn.Identity()
    model._dialog2brain_audio_adapter = {"audio_modalities": audio_modalities, "widths": widths, "pretrained_audio_width": pretrained_audio_width}

    def aggregate(batch: Any) -> torch.Tensor:
        tensors = []
        audio_tensors = []
        reference = next(batch.data[name] for name in model.feature_dims if name in batch.data)
        for modality in model.feature_dims:
            if modality in audio_modalities:
                audio_tensors.append(_project_modality(model, batch, modality, pretrained_audio_width, reference))
            else:
                tensors.append(_project_modality(model, batch, modality, widths[modality], reference))
        insert_at = min(list(model.feature_dims).index(name) for name in audio_modalities)
        tensors.insert(insert_at, model.audio_merge(torch.cat(audio_tensors, dim=-1)))
        return torch.cat(tensors, dim=-1)

    model.aggregate_features = aggregate


def build_model(modalities: list[str], n_vertices: int, duration: int, n_subjects: int, *, audio_fusion: str | None = None) -> nn.Module:
    from neuraltrain.models.common import SubjectLayers
    from tribev2.model import FmriEncoder

    config = FmriEncoder(**DEFAULT_BRAIN_CONFIG)
    assert config.subject_layers is not None
    config.subject_layers.n_subjects = n_subjects
    if isinstance(config.projector, SubjectLayers):
        config.projector.n_subjects = n_subjects
    model = config.build({name: FEATURE_SHAPES[name] for name in modalities}, n_vertices, duration)
    if audio_fusion == "linear" and {"audio_operator", "audio_participant"}.issubset(modalities):
        widths = _dual_audio_widths(modalities, config.hidden)
        apply_audio_projection_adapter(model, widths, pretrained_audio_width=config.hidden // 3)
    return model


def _resize_subject_tensor(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor | None:
    if source.ndim < 1 or target.ndim < 1 or source.shape[1:] != target.shape[1:]:
        return None
    out = target.clone()
    fill = source.mean(dim=0, keepdim=True).to(dtype=target.dtype)
    out[:] = fill
    rows = min(source.shape[0], target.shape[0])
    out[:rows] = source[:rows].to(dtype=target.dtype)
    return out


def assert_pretrained_compatible(preload: dict[str, Any], *, checkpoint: Path, context: str) -> None:
    skipped = [key for key in list(preload.get("skipped") or []) if not str(key).startswith("dialogue_head.")]
    dual_audio_skipped = list(preload.get("dual_audio_skipped") or [])
    if not skipped and not dual_audio_skipped:
        return
    raise RuntimeError(
        f"{context} requested pretrained checkpoint {checkpoint}, but some tensors had incompatible shapes. "
        f"skipped={skipped[:20]} dual_audio_skipped={dual_audio_skipped}. "
        "Use a checkpoint-compatible architecture (merged audio or audio_fusion='linear') or set pretrained:false."
    )


def load_checkpoint_partial(module: nn.Module, path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    source = checkpoint.get("state_dict", checkpoint)
    target = module.state_dict()
    audio_copied, audio_skipped = [], []
    audio_weight = source.get("model.projectors.audio.weight")
    audio_bias = source.get("model.projectors.audio.bias")
    if audio_weight is not None and {"model.projectors.audio_operator.weight", "model.projectors.audio_participant.weight"}.issubset(target):
        rows = target["model.projectors.audio_operator.weight"].shape[0]
        if audio_weight.shape == target["model.projectors.audio_operator.weight"].shape:
            for name in ("audio_operator", "audio_participant"):
                target[f"model.projectors.{name}.weight"] = audio_weight.to(dtype=target[f"model.projectors.{name}.weight"].dtype)
                audio_copied.append(f"model.projectors.{name}.weight")
                if audio_bias is not None and f"model.projectors.{name}.bias" in target and audio_bias.shape == target[f"model.projectors.{name}.bias"].shape:
                    target[f"model.projectors.{name}.bias"] = audio_bias.to(dtype=target[f"model.projectors.{name}.bias"].dtype)
                    audio_copied.append(f"model.projectors.{name}.bias")
        else:
            audio_skipped.append({"source": tuple(audio_weight.shape), "target_rows": int(rows)})
    loaded, resized, skipped = [], [], []
    for key, target_value in list(target.items()):
        if key in audio_copied:
            continue
        value = source.get(key)
        if value is None:
            continue
        if value.shape == target_value.shape:
            target[key] = value.to(dtype=target_value.dtype) if value.is_floating_point() else value
            loaded.append(key)
            continue
        if key in {"model.predictor.weights", "model.predictor.bias"}:
            candidate = _resize_subject_tensor(value, target_value)
            if candidate is not None:
                target[key] = candidate
                resized.append(key)
                continue
        skipped.append(key)
    module.load_state_dict(target)
    return {"loaded": len(loaded), "resized": resized, "dual_audio_copied": audio_copied, "dual_audio_skipped": audio_skipped, "skipped": skipped}


def load_checkpoint_strict_except_dialogue_head(module: nn.Module, path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    source = checkpoint.get("state_dict", checkpoint)
    target = module.state_dict()
    loaded: list[str] = []
    skipped_dialogue_head: list[str] = []
    missing_dialogue_head: list[str] = []
    unexpected_dialogue_head: list[str] = []
    for key, target_value in list(target.items()):
        value = source.get(key)
        if value is None:
            if key.startswith("dialogue_head."):
                missing_dialogue_head.append(key)
                continue
            raise RuntimeError(f"Checkpoint {path} is missing required tensor {key!r}")
        if value.shape == target_value.shape:
            target[key] = value.to(dtype=target_value.dtype) if value.is_floating_point() else value
            loaded.append(key)
            continue
        if key.startswith("dialogue_head."):
            skipped_dialogue_head.append(key)
            continue
        raise RuntimeError(f"Checkpoint {path} tensor {key!r} has shape {tuple(value.shape)}, expected {tuple(target_value.shape)}")
    for key in source:
        if key not in target:
            if str(key).startswith("dialogue_head."):
                unexpected_dialogue_head.append(str(key))
                continue
            raise RuntimeError(f"Checkpoint {path} contains unexpected tensor {key!r}")
    module.load_state_dict(target)
    return {
        "loaded": len(loaded),
        "skipped_dialogue_head": skipped_dialogue_head,
        "missing_dialogue_head": missing_dialogue_head,
        "unexpected_dialogue_head": unexpected_dialogue_head,
    }


def _mask_loss(prediction: torch.Tensor, target: torch.Tensor, states: torch.Tensor, train_state: str, fd_valid: torch.Tensor | None = None) -> torch.Tensor:
    mask = torch.ones_like(states, dtype=torch.bool) if train_state == "all" else states == {"none": 0, "production": 1, "comprehension": 2, "overlap": 3}[train_state]
    valid = ~((target == 0).all(dim=1))
    if fd_valid is not None:
        valid &= fd_valid.bool()
    mask &= valid
    if not mask.any():
        return torch.mean((prediction - target) ** 2)
    pred = prediction.transpose(1, 2)[mask]
    true = target.transpose(1, 2)[mask]
    return torch.mean((pred - true) ** 2)


class LitTribe(nn.Module):
    pass


def lightning_module(model: nn.Module, *, lr: float, total_steps: int, train_state: str, speaker_state_supervision: bool, speaker_state_weight: float, speaker_state_classes: int = 4) -> Any:
    import lightning.pytorch as pl

    if speaker_state_supervision and speaker_state_classes not in {len(STATE_NAMES), len(STATE16_NAMES)}:
        raise ValueError(f"speaker_state_classes must be 4 or 16, got {speaker_state_classes}")

    class Module(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.model = model
            self.lr = lr
            self.total_steps = total_steps
            self.train_state = train_state
            self.speaker_state_classes = speaker_state_classes
            self.dialogue_head = nn.Linear(model.config.hidden, speaker_state_classes) if speaker_state_supervision else None

        def _hidden(self, batch: Any) -> torch.Tensor:
            hidden = self.model.aggregate_features(batch)
            if hasattr(self.model, "temporal_smoothing"):
                hidden = self.model.temporal_smoothing(hidden.transpose(1, 2)).transpose(1, 2)
            if not self.model.config.linear_baseline:
                hidden = self.model.transformer_forward(hidden, batch.data.get("subject_id"))
            return hidden

        def forward(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
            hidden = self._hidden(batch)
            x = hidden.transpose(1, 2)
            if self.model.config.low_rank_head is not None:
                x = self.model.low_rank_head(x.transpose(1, 2)).transpose(1, 2)
            return self.model.pooler(self.model.predictor(x, batch.data.get("subject_id"))), hidden

        def _step(self, batch: Any, split: str) -> torch.Tensor:
            prediction, hidden = self(batch)
            target = batch.data["fmri"]
            state_ids = batch.data["state_ids"]
            fd_valid = batch.data.get("valid_ids")
            valid = ~((target == 0).all(dim=1))
            if fd_valid is not None:
                valid &= fd_valid.bool()
            loss = _mask_loss(prediction, target, state_ids, self.train_state if split == "train" else "all", fd_valid=fd_valid)
            if self.dialogue_head is not None:
                supervision_ids = batch.data["state16_ids"] if self.speaker_state_classes == len(STATE16_NAMES) else state_ids
                pooled = torch.nn.functional.adaptive_avg_pool1d(hidden.transpose(1, 2), supervision_ids.shape[-1]).transpose(1, 2)
                logits = self.dialogue_head(pooled)
                dialogue_valid = valid & (supervision_ids >= 0) & (supervision_ids < self.speaker_state_classes)
                if dialogue_valid.any():
                    loss = loss + speaker_state_weight * torch.nn.functional.cross_entropy(logits[dialogue_valid], supervision_ids[dialogue_valid])
            self.log(f"{split}/loss", loss, on_step=split == "train", on_epoch=True, prog_bar=True, batch_size=prediction.shape[0])
            return loss

        def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
            return self._step(batch, "train")

        def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
            return self._step(batch, "val")

        def configure_optimizers(self) -> Any:
            optimizer = torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=self.lr)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=self.lr, total_steps=max(1, self.total_steps), pct_start=0.1)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    return Module()


@torch.no_grad()
def predict_runs(module: Any, loader: DataLoader, runs: list[NeuralRun]) -> list[np.ndarray]:
    device = next(module.parameters()).device
    predictions = [np.zeros_like(run.y, dtype=np.float32) for run in runs]
    counts = [np.zeros((len(run.y), 1), dtype=np.float32) for run in runs]
    module.eval()
    for batch in loader:
        batch = batch.to(device)
        pred, _ = module(batch)
        pred_np = pred.detach().cpu().numpy().transpose(0, 2, 1)
        for index, segment in enumerate(batch.segments):
            run_index, start = int(segment.timeline), int(segment.start)
            stop = min(start + pred_np.shape[1], len(runs[run_index].y))
            predictions[run_index][start:stop] += pred_np[index, : stop - start]
            counts[run_index][start:stop] += 1
    return [
        (prediction / np.maximum(count, 1))[: run.n_timepoints]
        for run, prediction, count in zip(runs, predictions, counts)
    ]


def run_condition(config: dict[str, Any], *, condition: str, fold: int, dataset: str, split_name: str | None, output_dir: Path, run_name: str | None = None, dry_run: bool = False, eval_only: bool = False) -> dict[str, Any]:
    spec = _condition(config, condition)
    modalities = list(spec["modalities"])
    model_modalities = [_model_name(name) for name in modalities]
    if len(model_modalities) != len(set(model_modalities)):
        raise ValueError(f"Duplicate model modalities after aliasing: {modalities}")
    split = _load_split(_split_file(config, dataset, split_name), fold)
    if dry_run:
        return {"condition": condition, "fold": fold, **_dry_run_summary(config, dataset, split, modalities, model_modalities)}
    import lightning.pytorch as pl

    pl.seed_everything(int(config["tribe"].get("seed", 33)), workers=True)
    partitions = {name: load_runs(config, dataset, keys, modalities) for name, keys in split.items()}
    duration = int(config["tribe"].get("window_trs", 100))
    stride = int(config["tribe"].get("stride_trs", duration))
    partitions = {name: _pad_runs(runs, duration) for name, runs in partitions.items()}
    subjects = {subject: index for index, subject in enumerate(sorted({run.key.subject for runs in partitions.values() for run in runs}))}
    datasets = {name: WindowDataset(runs, make_windows(runs, duration, stride), subjects, duration, int(config["tribe"].get("jitter_trs", 0)) if name == "train" else 0) for name, runs in partitions.items()}
    speaker_state_classes = _speaker_state_classes(config)
    summary = {"condition": condition, "run_name": run_name or condition, "dataset": dataset, "fold": fold, "modalities": modalities, "model_modalities": model_modalities, "runs": {k: len(v) for k, v in partitions.items()}, "windows": {k: len(v) for k, v in datasets.items()}, "subjects": len(subjects), "speaker_state_classes": speaker_state_classes if bool(spec.get("speaker_state_supervision", False)) else 0}
    output = output_dir / (run_name or condition) / f"fold-{fold}"
    output.mkdir(parents=True, exist_ok=True)
    loaders = {name: DataLoader(ds, batch_size=int(config["tribe"].get("batch_size", 8)), shuffle=name == "train", num_workers=int(config["tribe"].get("num_workers", 4)), collate_fn=collate) for name, ds in datasets.items()}
    model = build_model(model_modalities, partitions["train"][0].y.shape[1], duration, len(subjects), audio_fusion=spec.get("audio_fusion"))
    steps = max(1, len(loaders["train"]) * int(config["tribe"].get("max_epochs", 15)))
    train_state = list(spec.get("masks") or ["all"])[0]
    module = lightning_module(model, lr=float(config["tribe"].get("lr", 1e-4)), total_steps=steps, train_state=train_state, speaker_state_supervision=bool(spec.get("speaker_state_supervision", False)), speaker_state_weight=float(config["tribe"].get("speaker_state_weight", 0.1)), speaker_state_classes=speaker_state_classes)

    if eval_only:
        # Rescore an already-trained checkpoint (e.g. to pick up metrics added after the
        # original training run, such as a Yeo17 network mapping that didn't exist yet) without
        # spending GPU time retraining a model we already have.
        existing_checkpoint = output / "best.ckpt"
        if not existing_checkpoint.exists():
            raise FileNotFoundError(f"--eval-only requires an existing checkpoint at {existing_checkpoint}")
        checkpoint_load = load_checkpoint_strict_except_dialogue_head(module, existing_checkpoint)
        preload = {"eval_only": True, "checkpoint": str(existing_checkpoint), **checkpoint_load}
        module.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        wandb_logger = None
    else:
        use_pretrained = bool(spec.get("pretrained", True))
        checkpoint = resolve_path(config, config["paths"]["pretrained_tribe_checkpoint"])
        if not use_pretrained:
            preload = {"pretrained": False}
        elif checkpoint.exists():
            preload = load_checkpoint_partial(module, checkpoint)
            if not bool(spec.get("allow_pretrained_projector_mismatch", False)):
                assert_pretrained_compatible(preload, checkpoint=checkpoint, context=f"{condition}/fold-{fold}")
        else:
            preload = {"missing_checkpoint": str(checkpoint)}
        from lightning.pytorch.callbacks import ModelCheckpoint

        from .wandb_utils import build_logger

        callback = ModelCheckpoint(dirpath=output, filename="best", monitor="val/loss", mode="min", save_top_k=1, save_weights_only=True)
        wandb_logger = build_logger(config, family="tribe_finetune", condition=run_name or condition, fold=fold, extra={"dataset": dataset, "condition": condition, "modalities": modalities})
        trainer = pl.Trainer(accelerator=config["tribe"].get("accelerator", "auto"), devices=int(config["tribe"].get("devices", 1)), precision=config["tribe"].get("precision", "bf16-mixed"), max_epochs=int(config["tribe"].get("max_epochs", 15)), callbacks=[callback], logger=wandb_logger if wandb_logger is not None else False, log_every_n_steps=5)
        trainer.fit(module, loaders["train"], loaders["validation"])
        if callback.best_model_path:
            load_checkpoint_strict_except_dialogue_head(module, Path(callback.best_model_path))
        module.to(trainer.strategy.root_device)

    predictions = predict_runs(module, loaders["test"], partitions["test"])
    network_ids = _load_network_ids(config)
    eval_states = list(config["evaluation"]["eval_states"])
    rows = []
    # Per-run vertex maps saved alongside the scalar metrics: aggregated by
    # dialog2brain.subject_vertex_maps into (n_subjects, n_vertices) group maps,
    # the input to the vertex-wise group t-test (vertex_stats). Same masking as
    # the scalars, so map and barplot agree. comp-prod contrast is model-free
    # (true) plus the model's predicted contrast, for the GT-contrast panel.
    subjects_out: list[str] = []
    runs_out: list[str] = []
    corr_maps: dict[str, list[np.ndarray]] = {state: [] for state in eval_states}
    true_contrasts: list[np.ndarray] = []
    pred_contrasts: list[np.ndarray] = []
    for run, prediction in zip(partitions["test"], predictions):
        y_true = run.y[: run.n_timepoints]
        run_states = run.states[: run.n_timepoints]
        valid = run.valid[: run.n_timepoints]
        rows.extend(evaluate_prediction(y_true, prediction, states=run_states, eval_states=eval_states, network_ids=network_ids, metadata={"family": "tribe_finetune", "condition": condition, "dataset": dataset, "subject": run.key.subject, "run": run.key.id, "fold": fold, "seed": config["tribe"].get("seed", 33), "modalities": ",".join(modalities), "train_state": train_state}, valid=valid))
        maps = state_vertex_maps(y_true, prediction, states=run_states, eval_states=eval_states, valid=valid)
        for state in eval_states:
            corr_maps[state].append(maps[state])
        true_contrasts.append(state_contrast_map(y_true, states=run_states, valid=valid))
        pred_contrasts.append(state_contrast_map(prediction, states=run_states, valid=valid))
        subjects_out.append(run.key.subject)
        runs_out.append(run.key.id)
    write_eval_rows(output / "metrics.csv", rows)
    np.savez_compressed(
        output / "vertex_maps.npz",
        subjects=np.array(subjects_out),
        runs=np.array(runs_out),
        eval_states=np.array(eval_states),
        true_comp_minus_prod=np.stack(true_contrasts).astype(np.float32),
        predicted_comp_minus_prod=np.stack(pred_contrasts).astype(np.float32),
        **{f"corr__{state}": np.stack(corr_maps[state]).astype(np.float32) for state in eval_states},
    )
    (output / "run_summary.json").write_text(json.dumps({**summary, "preload": preload, "rows": len(rows)}, indent=2, sort_keys=True) + "\n")
    if wandb_logger is not None:
        from .wandb_utils import log_final_metrics

        log_final_metrics(wandb_logger, rows)
    return {**summary, "output": str(output), "rows": len(rows), "preload": preload}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one TRIBE finetuning ablation fold from extracted embeddings.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--condition", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--dataset", default="dialog2brain")
    parser.add_argument("--split-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tribe_finetune"))
    parser.add_argument("--run-name", default=None, help="Output folder/W&B run name; metrics keep --condition.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="Rescore an existing checkpoint instead of training.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    result = run_condition(config, condition=args.condition, fold=args.fold, dataset=args.dataset, split_name=args.split_name, output_dir=resolve_path(config, args.output_dir), run_name=args.run_name, dry_run=args.dry_run, eval_only=args.eval_only)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
