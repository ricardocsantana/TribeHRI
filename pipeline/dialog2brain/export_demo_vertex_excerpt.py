"""Export a trimmed, full-vertex predicted-vs-true BOLD excerpt for the web demo.

This reuses the exact same fold-loading / inference path as
`dialog2brain.export_demo_trace` (which itself reuses
`dialog2brain.explainability._load_fold` / `_predict_runs`), so the predicted
values here are guaranteed identical to the network-level export and to
`metrics.csv` in outputs/tribe_finetune/<condition>/fold-<fold>/ -- nothing is
re-derived independently.

Unlike export_demo_trace.py (which averages to 17 Yeo network traces over the
full run), this script keeps all 20484 vertices but trims to a short TR
window, and quantizes to int16 so a browser can `fetch()` + decode the raw
bytes directly with a typed array (no npy/zip parsing client-side).

Vertex order follows the same left/right hemisphere convention as
`dialog2brain/plot_interpretability.py`'s `_hemi_values`: left hemisphere is
vertices [0:10242), right hemisphere is [10242:20484).

Output (all new files under outputs/demo/, nothing overwritten):
  - <run>_vertex_predicted.i16   flat little-endian int16, shape (n_tr, 20484), row-major (TR-major)
  - <run>_vertex_true.i16        same shape/layout, ground truth
  - <run>_vertex_excerpt_manifest.json  quantization + provenance + excerpt sanity-check correlations
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .data import resolve_path
from .explainability import _checkpoint_path, _device, _load_fold, _predict_runs
from .metrics import fisher_mean, state_mask, vertex_correlations

INT16_MIN = -32768
INT16_MAX = 32767
INT16_RANGE = INT16_MAX - INT16_MIN  # 65535


def quantize_i16(*arrays: np.ndarray, headroom: float = 0.05) -> tuple[list[np.ndarray], float, float]:
    """Pick one linear scale/offset from the combined min/max of all arrays
    (with `headroom` extra fraction of the span on each side), spanning the
    full int16 range, then quantize each array with it.

    float_value = int16_value * scale + offset
    int16_value = round((float_value - offset) / scale)
    """
    combined_min = min(float(a.min()) for a in arrays)
    combined_max = max(float(a.max()) for a in arrays)
    span = combined_max - combined_min
    pad = span * headroom if span > 0 else 1.0
    lo = combined_min - pad
    hi = combined_max + pad
    scale = (hi - lo) / INT16_RANGE
    offset = lo - scale * INT16_MIN
    quantized = []
    for array in arrays:
        values = np.round((array - offset) / scale)
        values = np.clip(values, INT16_MIN, INT16_MAX).astype("<i2")
        quantized.append(values)
    return quantized, float(scale), float(offset)


def _state_correlations(y_true: np.ndarray, y_pred: np.ndarray, states: np.ndarray) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for state in ("all", "production", "comprehension", "overlap", "none"):
        mask = state_mask(states, state)
        n_timepoints = int(mask.sum())
        if n_timepoints >= 2:
            value = fisher_mean(vertex_correlations(y_true[mask], y_pred[mask]))
        else:
            value = None
        out[state] = {"mean_vertex_correlation": value, "n_timepoints": n_timepoints}
    return out


def export_excerpt(
    config: dict[str, Any],
    *,
    condition: str,
    fold: int,
    dataset: str,
    split_name: str | None,
    run_id: str,
    device_name: str,
    tr_start_index: int,
    tr_end_index: int,
    output_dir: Path,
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
    if not (0 <= tr_start_index < tr_end_index <= n_tr):
        raise ValueError(f"Invalid TR window [{tr_start_index}, {tr_end_index}) for a {n_tr}-TR run")

    y_true_full = run.y[:n_tr]
    y_pred_full = predictions[index][:n_tr]
    states_full = run.states[:n_tr]

    y_true = y_true_full[tr_start_index:tr_end_index]
    y_pred = y_pred_full[tr_start_index:tr_end_index]
    states = states_full[tr_start_index:tr_end_index]
    n_timepoints, n_vertices = y_true.shape

    (quantized_pred, quantized_true), scale, offset = quantize_i16(y_pred, y_true)

    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / f"{run_id}_vertex_predicted.i16"
    true_path = output_dir / f"{run_id}_vertex_true.i16"
    quantized_pred.tofile(pred_path)
    quantized_true.tofile(true_path)

    whole_brain_r = fisher_mean(vertex_correlations(y_true, y_pred))
    per_state = _state_correlations(y_true, y_pred, states)

    manifest = {
        "subject": run.key.subject,
        "run": run.key.id,
        "dataset": dataset,
        "condition": condition,
        "fold": fold,
        "checkpoint": str(_checkpoint_path(config, condition, fold)),
        "modalities": modalities,
        "tr_start_index": tr_start_index,
        "tr_end_index": tr_end_index,
        "tr_end_index_convention": "exclusive (python slice), matches n_timepoints = tr_end_index - tr_start_index",
        "tr_seconds": 1.0,
        "n_timepoints": n_timepoints,
        "n_vertices": n_vertices,
        "hemisphere_convention": "left = vertices[0:10242), right = vertices[10242:20484) -- matches dialog2brain/plot_interpretability.py's _hemi_values (midpoint = n_vertices // 2)",
        "dtype": "int16",
        "byte_order": "little",
        "layout": "row-major, TR-major: flat index = tr_index * n_vertices + vertex_index",
        "scale": scale,
        "offset": offset,
        "dequantize_formula": "float_value = int16_value * scale + offset",
        "quantize_formula": "int16_value = round((float_value - offset) / scale)",
        "predicted_file": pred_path.name,
        "true_file": true_path.name,
        "predicted_file_bytes": pred_path.stat().st_size,
        "true_file_bytes": true_path.stat().st_size,
        "whole_brain_mean_vertex_correlation_excerpt": whole_brain_r,
        "per_state_whole_brain_correlation_excerpt": per_state,
    }
    manifest_path = output_dir / f"{run_id}_vertex_excerpt_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"manifest_path": str(manifest_path), **manifest}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trimmed full-vertex predicted-vs-true BOLD excerpt (quantized int16) for the web demo.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--condition", default=None, help="Defaults to tribe.best_architecture.name")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--dataset", default="dialog2brain")
    parser.add_argument("--split-name", default=None)
    parser.add_argument("--run-id", required=True, help="e.g. sub-22_run-02")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tr-start-index", type=int, required=True)
    parser.add_argument("--tr-end-index", type=int, required=True, help="Exclusive")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    condition = args.condition or config["tribe"]["best_architecture"]["name"]
    output_dir = resolve_path(config, args.output_dir)
    result = export_excerpt(
        config,
        condition=condition,
        fold=args.fold,
        dataset=args.dataset,
        split_name=args.split_name,
        run_id=args.run_id,
        device_name=args.device,
        tr_start_index=args.tr_start_index,
        tr_end_index=args.tr_end_index,
        output_dir=output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
