"""Export one held-out run's predicted-vs-actual BOLD trace for the web demo.

This script does NOT retrain or recompute anything the paper pipeline already
produced -- it reuses the exact fold-loading / inference path that
`dialog2brain.explainability` and `dialog2brain.tribe_finetune` use for
evaluation (same checkpoint loading, same windowing, same model forward pass),
so the numbers here are directly comparable to `metrics.csv` in
outputs/tribe_finetune/<condition>/fold-<fold>/.

For one chosen held-out subject/run it writes a single compact JSON with:
  - per-TR, per-Yeo17-network average predicted vs. true BOLD trace
  - whole-brain mean vertexwise correlation (sanity check)
  - per-conversational-state (production/comprehension/overlap/none/all)
    whole-brain correlation
  - per-TR conversational state id (for color-coding the demo chart)
  - paths to the matching audio/video media for playback

Nothing here overwrites existing files; output goes to a new outputs/demo/
directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .data import resolve_path
from .explainability import _checkpoint_path, _device, _load_fold, _load_network_ids, _predict_runs
from .metrics import STATE_NAMES, fisher_mean, state_mask, vertex_correlations


def _network_traces(values: np.ndarray, network_ids: np.ndarray, *, exclude_network: int | None = 0) -> dict[int, np.ndarray]:
    """Per-TR average of `values` (T, V) within each Yeo17 network id."""
    out: dict[int, np.ndarray] = {}
    for network in sorted(np.unique(network_ids).tolist()):
        if exclude_network is not None and int(network) == exclude_network:
            continue
        mask = network_ids == network
        out[int(network)] = values[:, mask].mean(axis=1)
    return out


def _media_paths(config: dict[str, Any], run_id: str) -> dict[str, str]:
    subject, run_part = run_id.split("_", 1)  # e.g. "sub-22", "run-02"
    media_root = resolve_path(config, "../../brainai/data")
    paths = {
        "video": media_root / "video" / f"{run_id}_synched.mp4",
        "audio_merged": media_root / "sound" / "merged" / f"{subject}_conversation_{run_part}_mono.wav",
        "audio_operator": media_root / "sound" / "operator" / f"{subject}_operator_{run_part}.wav",
    }
    # Participant audio only ships denoised, with an extra processing suffix.
    participant_dir = media_root / "sound" / "participant" / "denoised"
    participant_matches = sorted(participant_dir.glob(f"{subject}_participant-raw_{run_part}-*.wav")) if participant_dir.is_dir() else []
    if participant_matches:
        paths["audio_participant"] = participant_matches[0]
    return {name: str(path) for name, path in paths.items() if path.exists()}


def _state_correlations(y_true: np.ndarray, y_pred: np.ndarray, states: np.ndarray) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for state in ("all", "production", "comprehension", "overlap", "none"):
        mask = state_mask(states, state)
        n_timepoints = int(mask.sum())
        if n_timepoints >= 2:
            corr = vertex_correlations(y_true[mask], y_pred[mask])
            value = fisher_mean(corr)
        else:
            value = None
        out[state] = {"mean_vertex_correlation": value, "n_timepoints": n_timepoints}
    return out


def export_run(
    config: dict[str, Any],
    *,
    condition: str,
    fold: int,
    dataset: str,
    split_name: str | None,
    run_id: str,
    device_name: str,
    output_path: Path,
) -> dict[str, Any]:
    device = _device(device_name)
    module, loader, runs, modalities = _load_fold(
        config,
        condition=condition,
        fold=fold,
        dataset=dataset,
        split_name=split_name,
        device=device,
    )
    run_ids = [run.key.id for run in runs]
    if run_id not in run_ids:
        raise ValueError(f"{run_id!r} is not in the fold-{fold} test set: {run_ids}")

    predictions = _predict_runs(module, loader, runs)
    index = run_ids.index(run_id)
    run = runs[index]
    n_tr = run.n_timepoints
    y_true = run.y[:n_tr]
    y_pred = predictions[index][:n_tr]
    states = run.states[:n_tr]

    network_ids = _load_network_ids(config)
    if network_ids is None:
        raise RuntimeError("Yeo17 network mapping (paths.yeo17_network_ids) could not be loaded")

    true_networks = _network_traces(y_true, network_ids)
    pred_networks = _network_traces(y_pred, network_ids)
    vertex_counts = {int(net): int((network_ids == net).sum()) for net in true_networks}

    whole_brain_corr = vertex_correlations(y_true, y_pred)
    whole_brain_r = fisher_mean(whole_brain_corr)
    per_state = _state_correlations(y_true, y_pred, states)

    tr_seconds = 1.0  # confirmed from the brain parquet's `time` column (uniform 1.0s steps)

    payload = {
        "meta": {
            "subject": run.key.subject,
            "run": run.key.id,
            "dataset": dataset,
            "condition": condition,
            "fold": fold,
            "checkpoint": str(_checkpoint_path(config, condition, fold)),
            "modalities": modalities,
            "n_timepoints": n_tr,
            "n_vertices": int(y_true.shape[1]),
            "tr_seconds": tr_seconds,
            "state_names": list(STATE_NAMES),
            "whole_brain_mean_vertex_correlation": whole_brain_r,
            "per_state_whole_brain_correlation": per_state,
            "media": _media_paths(config, run.key.id),
        },
        "time_s": [round(t * tr_seconds, 3) for t in range(n_tr)],
        "state_ids": [int(s) for s in states],
        "networks": {
            str(network): {
                "n_vertices": vertex_counts[network],
                "true": [round(float(v), 5) for v in true_networks[network]],
                "predicted": [round(float(v), 5) for v in pred_networks[network]],
            }
            for network in sorted(true_networks)
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, sort_keys=True) + "\n")
    return payload["meta"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export one held-out run's predicted-vs-actual BOLD trace for the web demo.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--condition", default=None, help="Defaults to tribe.best_architecture.name")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--dataset", default="dialog2brain")
    parser.add_argument("--split-name", default=None)
    parser.add_argument("--run-id", required=True, help="e.g. sub-22_run-02")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("outputs/demo/demo_trace.json"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    condition = args.condition or config["tribe"]["best_architecture"]["name"]
    output_path = resolve_path(config, args.output)
    meta = export_run(
        config,
        condition=condition,
        fold=args.fold,
        dataset=args.dataset,
        split_name=args.split_name,
        run_id=args.run_id,
        device_name=args.device,
        output_path=output_path,
    )
    print(json.dumps({"output": str(output_path), **meta}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
