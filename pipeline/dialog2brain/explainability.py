from __future__ import annotations

import argparse
import contextlib
import csv
import itertools
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import load_config
from .data import resolve_path
from .linear_ridge import _load_split
from .metrics import fisher_mean, state_mask, vertex_correlations
from .tribe_finetune import (
    _condition,
    _load_network_ids,
    _model_name,
    _pad_runs,
    _split_file,
    _speaker_state_classes,
    build_model,
    collate,
    lightning_module,
    load_runs,
    load_checkpoint_strict_except_dialogue_head,
    make_windows,
    WindowDataset,
)
from .transfer import (
    _architecture_for_source,
    _checkpoint_for_source,
    _dataset_modalities,
    _native_dataset_for_source,
    _transfer_condition,
    apply_dropout_subject_head,
    load_checkpoint_partial,
)


MODALITY_DISPLAY = {
    "text_without_tags": "text",
    "audio_operator": "operator_audio",
    "audio_participant": "participant_audio",
    "video": "video",
}


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _checkpoint_path(config: dict[str, Any], condition: str, fold: int,
                     checkpoint_dir: Path | None = None) -> Path:
    # `checkpoint_dir` addresses a tribe_finetune run by its OUTPUT folder rather than by
    # architecture name. Every TribeHRI arm shares one condition name
    # (full_train_dual_audio_linear_fusion) and is distinguished only by run_name, so the
    # legacy <dir>/<condition>/fold-N layout below cannot reach any of them. When given,
    # `condition` is used only to resolve the architecture spec.
    if checkpoint_dir is not None:
        return resolve_path(config, checkpoint_dir) / f"fold-{fold}" / "best.ckpt"
    base = resolve_path(config, config["paths"]["dialog2brain_best_checkpoint_dir"])
    return base / condition / f"fold-{fold}" / "best.ckpt"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_fold(
    config: dict[str, Any],
    *,
    condition: str,
    fold: int,
    dataset: str,
    split_name: str | None,
    device: torch.device,
    checkpoint_dir: Path | None = None,
) -> tuple[Any, DataLoader, list[Any], list[str]]:
    spec = _condition(config, condition)
    modalities = list(spec["modalities"])
    model_modalities = [_model_name(name) for name in modalities]
    if len(model_modalities) != len(set(model_modalities)):
        raise ValueError(f"Duplicate model modalities after aliasing: {modalities}")

    split = _load_split(_split_file(config, dataset, split_name), fold)
    duration = int(config["tribe"].get("window_trs", 100))
    stride = int(config["tribe"].get("stride_trs", duration))

    # Only the TEST partition is ever scored here, so only it is loaded. tribe_finetune builds
    # its subject index from the sorted union of train+validation+test subjects; that union is
    # recoverable from the split manifest's RunKeys without touching a single parquet file, and
    # it must match exactly or every subject would be scored through another subject's readout
    # row. Verified identical for the paired and NE LORO arms before this was enabled, and
    # asserted below so a future split edit fails loudly instead of silently misaligning.
    # Loading all three partitions cost 9x the I/O it needed on the pooled arms (533 runs to
    # score 59) and dominated runtime -- these jobs took as long as training for that reason.
    subjects = {
        subject: index
        for index, subject in enumerate(
            sorted({key.subject for keys in split.values() for key in keys})
        )
    }
    test = _pad_runs(load_runs(config, dataset, split["test"], modalities), duration)
    unknown = {run.key.subject for run in test} - set(subjects)
    if unknown:
        raise ValueError(
            f"Test subjects missing from the split-derived subject index: {sorted(unknown)}. "
            "The readout rows would not align with the checkpoint."
        )
    n_vertices = test[0].y.shape[1]
    test_dataset = WindowDataset(test, make_windows(test, duration, stride), subjects, duration, jitter=0)
    loader = DataLoader(
        test_dataset,
        batch_size=int(config["tribe"].get("batch_size", 8)),
        shuffle=False,
        num_workers=int(config["tribe"].get("num_workers", 4)),
        collate_fn=collate,
    )

    model = build_model(
        model_modalities,
        n_vertices,
        duration,
        len(subjects),
        audio_fusion=spec.get("audio_fusion"),
    )
    module = lightning_module(
        model,
        lr=float(config["tribe"].get("lr", 1e-4)),
        total_steps=1,
        train_state=list(spec.get("masks") or ["all"])[0],
        speaker_state_supervision=bool(spec.get("speaker_state_supervision", False)),
        speaker_state_weight=float(config["tribe"].get("speaker_state_weight", 0.1)),
        speaker_state_classes=_speaker_state_classes(config),
    )
    checkpoint = _checkpoint_path(config, condition, fold, checkpoint_dir)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    load_checkpoint_strict_except_dialogue_head(module, checkpoint)
    module.to(device)
    module.eval()
    return module, loader, test, modalities


def _load_transfer_zero_shot_fold(
    config: dict[str, Any],
    *,
    transfer_condition: str,
    fold: int,
    dataset: str,
    split_name: str | None,
    device: torch.device,
) -> tuple[Any, DataLoader, list[Any], list[str]]:
    spec = _transfer_condition(config, transfer_condition)
    source_weights = spec["source_weights"]
    architecture = _architecture_for_source(config, source_weights)
    modalities, model_modalities = _dataset_modalities(architecture)
    checkpoint = _checkpoint_for_source(config, source_weights, fold)
    split = _load_split(_split_file(config, dataset, split_name), fold)
    duration = int(config["tribe"].get("window_trs", 100))
    stride = int(config["tribe"].get("stride_trs", duration))
    runs = load_runs(config, dataset, split["test"], modalities)
    runs = _pad_runs(runs, duration)
    subjects = {subject: index for index, subject in enumerate(sorted({run.key.subject for run in runs}))}
    dataset_obj = WindowDataset(runs, make_windows(runs, duration, stride), subjects, duration, jitter=0)
    loader = DataLoader(
        dataset_obj,
        batch_size=int(config["tribe"].get("batch_size", 8)),
        shuffle=False,
        num_workers=int(config["tribe"].get("num_workers", 4)),
        collate_fn=collate,
    )
    model = build_model(model_modalities, runs[0].y.shape[1], duration, len(subjects), audio_fusion=architecture.get("audio_fusion"))
    module = lightning_module(
        model,
        lr=0.0,
        total_steps=1,
        train_state=list(architecture.get("masks") or ["all"])[0],
        speaker_state_supervision=bool(architecture.get("speaker_state_supervision", False)),
        speaker_state_weight=float(config["tribe"].get("speaker_state_weight", 0.1)),
        speaker_state_classes=_speaker_state_classes(config),
    )
    load_checkpoint_partial(module, checkpoint)
    native_dataset = _native_dataset_for_source(source_weights)
    force_average = source_weights != "tribe_pretrained" and (native_dataset != dataset or bool(spec.get("subject_head") == "average"))
    if force_average:
        apply_dropout_subject_head(module, checkpoint)
    module.to(device)
    module.eval()
    return module, loader, runs, modalities


def _load_transfer_finetuned_fold(
    config: dict[str, Any],
    *,
    transfer_condition: str,
    fold: int,
    eval_dataset: str,
    split_name: str | None,
    transfer_output_dir: Path,
    device: torch.device,
) -> tuple[Any, DataLoader, list[Any], list[str]]:
    # For a transfer condition that was actually fine-tuned (train_dataset != none), the
    # checkpoint that matters is the one the training run produced under transfer_output_dir,
    # not the source checkpoint _checkpoint_for_source resolves to. Subject indices must be
    # rebuilt exactly as run_transfer_condition built them at train time: the sorted union of
    # train+val+test subjects for that fold's train_dataset split.
    spec = _transfer_condition(config, transfer_condition)
    train_dataset = spec["train_dataset"]
    architecture = _architecture_for_source(config, spec["source_weights"])
    modalities, model_modalities = _dataset_modalities(architecture)

    split = _load_split(_split_file(config, train_dataset, split_name), fold)
    partitions = {name: load_runs(config, train_dataset, keys, modalities) for name, keys in split.items()}
    duration = int(config["tribe"].get("window_trs", 100))
    stride = int(config["tribe"].get("stride_trs", duration))
    partitions = {name: _pad_runs(runs, duration) for name, runs in partitions.items()}
    subjects = {
        subject: index
        for index, subject in enumerate(sorted({run.key.subject for runs in partitions.values() for run in runs}))
    }

    if eval_dataset == train_dataset:
        test = partitions["test"]
    else:
        eval_split = _load_split(_split_file(config, eval_dataset, split_name), fold)
        test = _pad_runs(load_runs(config, eval_dataset, eval_split["test"], modalities), duration)

    test_dataset = WindowDataset(test, make_windows(test, duration, stride), subjects, duration, jitter=0)
    loader = DataLoader(
        test_dataset,
        batch_size=int(config["tribe"].get("batch_size", 8)),
        shuffle=False,
        num_workers=int(config["tribe"].get("num_workers", 4)),
        collate_fn=collate,
    )

    model = build_model(
        model_modalities,
        partitions["train"][0].y.shape[1],
        duration,
        len(subjects),
        audio_fusion=architecture.get("audio_fusion"),
    )
    module = lightning_module(
        model,
        lr=float(config["tribe"].get("lr", 1e-4)),
        total_steps=1,
        train_state=list(architecture.get("masks") or ["all"])[0],
        speaker_state_supervision=bool(architecture.get("speaker_state_supervision", False)),
        speaker_state_weight=float(config["tribe"].get("speaker_state_weight", 0.1)),
        speaker_state_classes=_speaker_state_classes(config),
    )
    checkpoint = transfer_output_dir / transfer_condition / f"fold-{fold}" / "best.ckpt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing fine-tuned transfer checkpoint: {checkpoint}")
    load_checkpoint_strict_except_dialogue_head(module, checkpoint)
    module.to(device)
    module.eval()
    return module, loader, test, modalities


@contextlib.contextmanager
def _zeroed_projectors(module: Any, masked: Iterable[str]):
    """Zero a modality's PROJECTED token, which is what training-time dropout does.

    tribe_finetune._project_modality zeroes `data` immediately AFTER
    `model.projectors[modality](...)` when modality_dropout fires, so an absent modality
    reaches the trunk as an exact zero vector -- and, for the two audio streams, as zeros fed
    into `audio_merge` (whose own bias therefore still applies, exactly as in training).

    The previous implementation zeroed the RAW features instead and let them pass through the
    projector, a Linear(bias=True), so a "removed" modality arrived as that projector's bias
    (trained norms 0.49-0.86 over 384 dims here) rather than as zero. That put every coalition
    off-distribution and, worse for this analysis, biased Shapley contrasts BETWEEN
    checkpoints, whose biases differ.

    Removing the keys outright is not an option either: `aggregate` picks its batch-shape
    reference with `next(batch.data[name] for name in model.feature_dims if name in
    batch.data)`, which raises StopIteration on the empty coalition. So the keys stay and the
    projector output is zeroed instead -- matching training exactly. See SHAPLEY_PLAN.md Gap 0.
    """
    masked = set(masked)
    model = module.model
    projectors = getattr(model, "projectors", None)
    if projectors is None or not masked:
        yield
        return
    originals = {name: projectors[name].forward for name in masked if name in projectors}

    def _zero(inner):
        def forward(*args, **kwargs):
            return torch.zeros_like(inner(*args, **kwargs))
        return forward

    try:
        for name, inner in originals.items():
            projectors[name].forward = _zero(inner)
        yield
    finally:
        for name, inner in originals.items():
            projectors[name].forward = inner


@torch.no_grad()
def _predict_runs(
    module: Any,
    loader: DataLoader,
    runs: list[Any],
    *,
    modalities: Iterable[str] | None = None,
) -> list[np.ndarray]:
    device = next(module.parameters()).device
    predictions = [np.zeros_like(run.y, dtype=np.float32) for run in runs]
    counts = [np.zeros((len(run.y), 1), dtype=np.float32) for run in runs]
    all_model_modalities = list(getattr(module.model, "feature_dims", {}) or {})
    masked = [] if modalities is None else [m for m in all_model_modalities if m not in set(modalities)]
    for batch in loader:
        batch = batch.to(device)
        with _zeroed_projectors(module, masked):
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


def _contrast(run: Any, values: np.ndarray) -> np.ndarray | None:
    comp = state_mask(run.states[: run.n_timepoints], "comprehension")
    prod = state_mask(run.states[: run.n_timepoints], "production")
    if comp.sum() == 0 or prod.sum() == 0:
        return None
    values = values[: run.n_timepoints]
    return values[comp].mean(axis=0) - values[prod].mean(axis=0)


def _vector_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return math.nan
    return float(vertex_correlations(a[mask, None], b[mask, None])[0])


def _network_rows(
    values: np.ndarray,
    network_ids: np.ndarray | None,
    *,
    metadata: dict[str, Any],
    metric: str,
) -> list[dict[str, Any]]:
    rows = [{**metadata, "network": "all", "metric": metric, "value": fisher_mean(values)}]
    if network_ids is None:
        return rows
    for network in sorted(np.unique(network_ids).tolist()):
        if int(network) == 0:
            continue
        mask = network_ids == network
        rows.append(
            {
                **metadata,
                "network": int(network),
                "metric": metric,
                "value": fisher_mean(values[mask]),
                "n_vertices": int(mask.sum()),
            }
        )
    return rows


def run_state_contrast(
    config: dict[str, Any],
    *,
    condition: str,
    fold: int,
    dataset: str,
    split_name: str | None,
    output_dir: Path,
    device_name: str,
    transfer_condition: str | None = None,
    transfer_output_dir: Path | None = None,
) -> dict[str, Any]:
    device = _device(device_name)
    if transfer_condition is None:
        module, loader, runs, modalities = _load_fold(
            config,
            condition=condition,
            fold=fold,
            dataset=dataset,
            split_name=split_name,
            device=device,
        )
        output_condition = condition
    elif _transfer_condition(config, transfer_condition).get("train_dataset", "none") in (None, "none"):
        module, loader, runs, modalities = _load_transfer_zero_shot_fold(
            config,
            transfer_condition=transfer_condition,
            fold=fold,
            dataset=dataset,
            split_name=split_name,
            device=device,
        )
        output_condition = transfer_condition
    else:
        module, loader, runs, modalities = _load_transfer_finetuned_fold(
            config,
            transfer_condition=transfer_condition,
            fold=fold,
            eval_dataset=dataset,
            split_name=split_name,
            transfer_output_dir=transfer_output_dir or Path("outputs/transfer"),
            device=device,
        )
        output_condition = transfer_condition
    predictions = _predict_runs(module, loader, runs)
    true_contrasts = []
    pred_contrasts = []
    for run, prediction in zip(runs, predictions):
        true = _contrast(run, run.y)
        pred = _contrast(run, prediction)
        if true is None or pred is None:
            continue
        true_contrasts.append(true)
        pred_contrasts.append(pred)
    if not true_contrasts:
        raise ValueError("No test runs contained both comprehension and production samples")

    true_mean = np.mean(np.stack(true_contrasts), axis=0).astype(np.float32)
    pred_mean = np.mean(np.stack(pred_contrasts), axis=0).astype(np.float32)
    agreement = _vector_corr(true_mean, pred_mean)
    output = output_dir / "state_contrast" / output_condition / f"fold-{fold}"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "contrast_maps.npz",
        true_comprehension_minus_production=true_mean,
        predicted_comprehension_minus_production=pred_mean,
        map_correlation=np.array([agreement], dtype=np.float32),
    )

    network_ids = _load_network_ids(config)
    meta = {
        "family": "tribe_explainability",
        "condition": output_condition,
        "method": "state_contrast",
        "dataset": dataset,
        "fold": fold,
        "seed": config["tribe"].get("seed", 33),
        "modalities": ",".join(modalities),
    }
    rows = [
        {**meta, "network": "all", "metric": "contrast_map_correlation", "value": agreement},
        *_network_rows(true_mean, network_ids, metadata=meta, metric="true_comprehension_minus_production"),
        *_network_rows(pred_mean, network_ids, metadata=meta, metric="predicted_comprehension_minus_production"),
    ]
    _write_csv(output / "metrics.csv", rows)
    from .wandb_utils import log_summary

    log_summary(config, family="tribe_explainability", condition=output_condition, fold=fold, rows=rows, extra={"method": "state_contrast"})
    return {
        "method": "state_contrast",
        "fold": fold,
        "output": str(output),
        "runs": len(runs),
        "map_correlation": agreement,
    }


def _concat_state_by_subject(
    runs: list[Any], predictions: list[np.ndarray], eval_state: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Same concatenation as _concat_state, but grouped by subject.

    Costs nothing extra -- the predictions are already computed -- and is what turns Shapley
    from n=5 folds into n=subjects, which every subject-level contrast needs (they are
    all paired within-subject vertexwise tests).
    """
    parts: dict[str, tuple[list, list]] = {}
    for run, prediction in zip(runs, predictions):
        mask = state_mask(run.states[: run.n_timepoints], eval_state)
        true_l, pred_l = parts.setdefault(run.key.subject, ([], []))
        true_l.append(run.y[: run.n_timepoints][mask])
        pred_l.append(prediction[: run.n_timepoints][mask])
    return {
        subject: (np.concatenate(t, axis=0), np.concatenate(p, axis=0))
        for subject, (t, p) in parts.items()
    }


def _concat_state(runs: list[Any], predictions: list[np.ndarray], eval_state: str) -> tuple[np.ndarray, np.ndarray]:
    true_parts = []
    pred_parts = []
    for run, prediction in zip(runs, predictions):
        mask = state_mask(run.states[: run.n_timepoints], eval_state)
        true_parts.append(run.y[: run.n_timepoints][mask])
        pred_parts.append(prediction[: run.n_timepoints][mask])
    return np.concatenate(true_parts, axis=0), np.concatenate(pred_parts, axis=0)


def _coalitions(modalities: list[str]) -> list[tuple[str, ...]]:
    out = []
    for size in range(len(modalities) + 1):
        out.extend(tuple(combo) for combo in itertools.combinations(modalities, size))
    return out


def _shapley(values: dict[tuple[str, ...], np.ndarray], modalities: list[str]) -> dict[str, np.ndarray]:
    n_modalities = len(modalities)
    scores = {modality: np.zeros_like(next(iter(values.values())), dtype=np.float64) for modality in modalities}
    for modality in modalities:
        others = [item for item in modalities if item != modality]
        for subset in _coalitions(others):
            subset_key = tuple(sorted(subset))
            with_modality = tuple(sorted((*subset, modality)))
            weight = math.factorial(len(subset)) * math.factorial(n_modalities - len(subset) - 1) / math.factorial(n_modalities)
            scores[modality] += weight * (values[with_modality] - values[subset_key])
    return {key: value.astype(np.float32) for key, value in scores.items()}


def _parse_eval_states(eval_state: str) -> list[str]:
    states = [item.strip() for item in str(eval_state).split(",") if item.strip()]
    return states or ["all"]


def run_shapley_modality(
    config: dict[str, Any],
    *,
    condition: str,
    fold: int,
    dataset: str,
    split_name: str | None,
    output_dir: Path,
    device_name: str,
    eval_state: str,
    transfer_condition: str | None = None,
    transfer_output_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    requested_states = _parse_eval_states(eval_state)
    device = _device(device_name)
    if transfer_condition is None:
        module, loader, runs, source_modalities = _load_fold(
            config,
            condition=condition,
            fold=fold,
            dataset=dataset,
            split_name=split_name,
            device=device,
            checkpoint_dir=checkpoint_dir,
        )
        output_condition = condition
    elif _transfer_condition(config, transfer_condition).get("train_dataset", "none") in (None, "none"):
        module, loader, runs, source_modalities = _load_transfer_zero_shot_fold(
            config,
            transfer_condition=transfer_condition,
            fold=fold,
            dataset=dataset,
            split_name=split_name,
            device=device,
        )
        output_condition = transfer_condition
    else:
        module, loader, runs, source_modalities = _load_transfer_finetuned_fold(
            config,
            transfer_condition=transfer_condition,
            fold=fold,
            eval_dataset=dataset,
            split_name=split_name,
            transfer_output_dir=transfer_output_dir or Path("outputs/transfer"),
            device=device,
        )
        output_condition = transfer_condition
    model_modalities = [_model_name(name) for name in source_modalities]
    source_by_model = dict(zip(model_modalities, source_modalities))
    coalition_values_by_state: dict[str, dict[tuple[str, ...], np.ndarray]] = {state: {} for state in requested_states}
    # Per-subject coalition values, so Shapley can be taken per subject afterwards. Free: the
    # predictions are already computed. Every contrast these maps feed is a paired
    # within-subject vertexwise test, which n=5 folds cannot support.
    subjects = sorted({run.key.subject for run in runs})
    subject_values: dict[str, dict[tuple[str, ...], dict[str, np.ndarray]]] = {
        state: {} for state in requested_states
    }
    full_predictions: np.ndarray | None = None
    for coalition in _coalitions(model_modalities):
        predictions = _predict_runs(module, loader, runs, modalities=coalition)
        key = tuple(sorted(coalition))
        if len(coalition) == len(model_modalities):
            # Keep the full-model prediction so a second checkpoint's run can be correlated
            # against it vertexwise -- a divergence map that, unlike an accuracy difference,
            # is not bounded by the noise ceiling.
            full_predictions = np.concatenate(
                [p[: r.n_timepoints] for r, p in zip(runs, predictions)], axis=0
            ).astype(np.float32)
        for state in requested_states:
            y_true, y_pred = _concat_state(runs, predictions, state)
            coalition_values_by_state[state][key] = (
                vertex_correlations(y_true, y_pred)
                if len(y_true) >= 2
                else np.full(runs[0].y.shape[1], np.nan, dtype=np.float32)
            )
            per_subject = _concat_state_by_subject(runs, predictions, state)
            subject_values[state][key] = {
                subject: (
                    vertex_correlations(t, p)
                    if len(t) >= 2
                    else np.full(runs[0].y.shape[1], np.nan, dtype=np.float32)
                )
                for subject, (t, p) in per_subject.items()
            }

    network_ids = _load_network_ids(config)
    output_paths = []
    all_rows = []
    for state in requested_states:
        coalition_values = coalition_values_by_state[state]
        shapley = _shapley(coalition_values, model_modalities)
        stacked = np.stack([shapley[name] for name in model_modalities])
        finite = np.where(np.isfinite(stacked), stacked, -np.inf)
        winner_index = np.argmax(finite, axis=0).astype(np.int16)
        winner_value = np.max(finite, axis=0)
        winner_index[winner_value <= 0] = -1

        singleton_scores = np.stack([coalition_values[(name,)] for name in model_modalities]).astype(np.float32)

        output = output_dir / "shapley_modality" / output_condition
        if state != "all":
            output = output / f"state-{state}"
        output = output / f"fold-{fold}"
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output / "shapley_maps.npz",
            modalities=np.array([source_by_model[name] for name in model_modalities]),
            model_modalities=np.array(model_modalities),
            shapley=stacked.astype(np.float32),
            singleton_scores=singleton_scores,
            winner_modality_index=winner_index,
            full_model_vertex_correlation=coalition_values[tuple(sorted(model_modalities))].astype(np.float32),
        )

        # Per-subject Shapley. Coalition correlations are kept as well, because combining
        # across folds must Fisher-average the COALITION values and take Shapley last --
        # Shapley is linear in the coalition values but Fisher-mean is not, so taking Shapley
        # per fold and averaging afterwards is not the same estimator.
        present = [s for s in subjects if s in subject_values[state][tuple(sorted(model_modalities))]]
        per_subject_coalitions = np.stack([
            np.stack([subject_values[state][tuple(sorted(c))][subject]
                      for c in _coalitions(model_modalities)])
            for subject in present
        ]).astype(np.float32)                     # (n_subjects, n_coalitions, n_vertices)
        per_subject_shapley = np.stack([
            np.stack([_shapley({tuple(sorted(c)): subject_values[state][tuple(sorted(c))][subject]
                                for c in _coalitions(model_modalities)}, model_modalities)[name]
                      for name in model_modalities])
            for subject in present
        ]).astype(np.float32)                     # (n_subjects, n_modalities, n_vertices)
        np.savez_compressed(
            output / "shapley_by_subject.npz",
            subjects=np.array(present),
            modalities=np.array([source_by_model[name] for name in model_modalities]),
            model_modalities=np.array(model_modalities),
            coalitions=np.array([",".join(sorted(c)) for c in _coalitions(model_modalities)]),
            coalition_values=per_subject_coalitions,
            shapley=per_subject_shapley,
        )

        meta = {
            "family": "tribe_explainability",
            "condition": output_condition,
            "method": "shapley_modality",
            "dataset": dataset,
            "fold": fold,
            "seed": config["tribe"].get("seed", 33),
            "eval_state": state,
        }
        rows = []
        for model_name in model_modalities:
            source_name = source_by_model[model_name]
            rows.extend(
                _network_rows(
                    shapley[model_name],
                    network_ids,
                    metadata={
                        **meta,
                        "modality": source_name,
                        "display_modality": MODALITY_DISPLAY.get(source_name, source_name),
                    },
                    metric="vertexwise_correlation_shapley",
                )
            )
        _write_csv(output / "metrics.csv", rows)
        all_rows.extend(rows)
        output_paths.append(str(output))

    if full_predictions is not None:
        # One timecourse per fold, concatenated over the fold's test runs in loader order.
        # Two arms scored on the SAME split are directly comparable vertex by vertex, which is
        # what the prediction-divergence map needs.
        base = output_dir / "shapley_modality" / output_condition / f"fold-{fold}"
        base.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            base / "full_model_predictions.npz",
            predictions=full_predictions,
            run_ids=np.array([str(run.key.id) for run in runs]),
            run_lengths=np.array([int(run.n_timepoints) for run in runs]),
            subjects=np.array([str(run.key.subject) for run in runs]),
        )

    from .wandb_utils import log_summary

    log_summary(
        config,
        family="tribe_explainability",
        condition=output_condition,
        fold=fold,
        rows=all_rows,
        extra={"method": "shapley_modality", "eval_states": ",".join(requested_states)},
    )
    return {
        "method": "shapley_modality",
        "fold": fold,
        "outputs": output_paths,
        "runs": len(runs),
        "coalitions": len(_coalitions(model_modalities)),
        "eval_states": requested_states,
    }

def run_method(
    config: dict[str, Any],
    *,
    method: str,
    condition: str,
    fold: int,
    dataset: str,
    split_name: str | None,
    output_dir: Path,
    device_name: str,
    eval_state: str,
    transfer_condition: str | None = None,
    transfer_output_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    if method == "state_contrast":
        return run_state_contrast(
            config,
            condition=condition,
            fold=fold,
            dataset=dataset,
            split_name=split_name,
            output_dir=output_dir,
            device_name=device_name,
            transfer_condition=transfer_condition,
            transfer_output_dir=transfer_output_dir,
        )
    if method == "shapley_modality":
        return run_shapley_modality(
            config,
            condition=condition,
            fold=fold,
            dataset=dataset,
            split_name=split_name,
            output_dir=output_dir,
            device_name=device_name,
            eval_state=eval_state,
            transfer_condition=transfer_condition,
            transfer_output_dir=transfer_output_dir,
            checkpoint_dir=checkpoint_dir,
        )
    raise ValueError(f"Unknown explainability method {method!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one dialog2brain TRIBE explainability fold.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--method", required=True, choices=["state_contrast", "shapley_modality"])
    parser.add_argument("--condition", default=None)
    parser.add_argument("--transfer-condition", default=None)
    parser.add_argument("--transfer-output-dir", type=Path, default=Path("outputs/transfer"))
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--dataset", default="dialog2brain")
    parser.add_argument("--split-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/interpretability"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval-state", default="all")
    parser.add_argument("--checkpoint-dir", type=Path, default=None,
                        help="Address a tribe_finetune run by its output folder "
                             "(<dir>/fold-N/best.ckpt) instead of <best_checkpoint_dir>/<condition>/. "
                             "Required for any arm distinguished by run_name rather than architecture name.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    condition = args.condition or config["tribe"]["best_architecture"]["name"]
    result = run_method(
        config,
        method=args.method,
        condition=condition,
        fold=args.fold,
        dataset=args.dataset,
        split_name=args.split_name,
        output_dir=resolve_path(config, args.output_dir),
        device_name=args.device,
        eval_state=args.eval_state,
        transfer_condition=args.transfer_condition,
        transfer_output_dir=resolve_path(config, args.transfer_output_dir),
        checkpoint_dir=args.checkpoint_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
