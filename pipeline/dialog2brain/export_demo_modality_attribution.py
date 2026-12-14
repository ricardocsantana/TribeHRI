"""Export a per-(timepoint, vertex) "dominant input modality" map for the web demo's live brain
viewer.

This is NOT the paper's headline Shapley numbers. `dialog2brain.explainability.run_shapley_modality`
explains held-out prediction ACCURACY (vertex-wise correlation aggregated over the whole test fold),
which cannot be computed at a single timepoint. This script instead explains what the model's own
predicted BOLD VALUE is driven by at each instant: for every (TR, vertex) in the excerpt, it runs the
frozen model on all 2**4 modality coalitions (reusing the exact same `_load_fold` / `_predict_runs` /
`_masked_batch` / `_coalitions` / `_shapley` machinery as the paper's real Shapley computation, just
with per-instant predicted values as the value function instead of aggregate correlation), then picks
the modality with the largest positive Shapley contribution to the predicted value at that instant.

Mirrors export_demo_vertex_excerpt.py's structure and output conventions (flat quantized arrays,
row-major TR-major layout, a JSON manifest with provenance) so the two exports are easy to reason
about side by side.

Output (all new files under outputs/demo/, nothing overwritten):
  - <run>_modality_winner.i8    flat int8, shape (n_tr, 20484), row-major (TR-major); index into
                                 the manifest's modalities_order, or -1 if no modality has a positive
                                 Shapley contribution to the predicted value at that (TR, vertex).
  - <run>_modality_margin.i16   flat int16, same shape/layout; quantized top1-minus-runner-up Shapley
                                 margin (always >= 0), for frontend confidence/opacity.
  - <run>_modality_attribution_manifest.json  quantization + provenance + modality display/colors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .data import resolve_path
from .explainability import (
    _checkpoint_path,
    _coalitions,
    _device,
    _load_fold,
    _model_name,
    _predict_runs,
    _shapley,
)
from .export_demo_vertex_excerpt import quantize_i16
from .plot_interpretability import DISPLAY_MODALITY, MODALITY_COLORS

NO_DOMINANT_MODALITY = -1


def export_attribution(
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
    module, loader, runs, source_modalities = _load_fold(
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
    index = run_ids.index(run_id)
    run = runs[index]
    n_tr = run.n_timepoints
    if not (0 <= tr_start_index < tr_end_index <= n_tr):
        raise ValueError(f"Invalid TR window [{tr_start_index}, {tr_end_index}) for a {n_tr}-TR run")

    model_modalities = [_model_name(name) for name in source_modalities]
    if len(model_modalities) != len(set(model_modalities)):
        raise ValueError(f"Duplicate model modalities after aliasing: {source_modalities}")
    source_by_model = dict(zip(model_modalities, source_modalities))

    coalitions = _coalitions(model_modalities)
    coalition_values: dict[tuple[str, ...], np.ndarray] = {}
    for coalition in coalitions:
        predictions = _predict_runs(module, loader, runs, modalities=coalition)
        window = predictions[index][tr_start_index:tr_end_index]  # (T, V)
        coalition_values[tuple(sorted(coalition))] = window

    shapley = _shapley(coalition_values, model_modalities)  # dict[model_modality] -> (T, V)
    stacked = np.stack([shapley[name] for name in model_modalities])  # (4, T, V)
    n_timepoints, n_vertices = stacked.shape[1], stacked.shape[2]

    winner = np.argmax(stacked, axis=0).astype(np.int8)
    top1 = np.take_along_axis(stacked, winner[np.newaxis], axis=0)[0]
    top2 = np.sort(stacked, axis=0)[-2]
    margin = (top1 - top2).astype(np.float32)
    # Mirror explainability.py's own "no dominant modality" sentinel: a vertex where masking every
    # modality individually would help (or not hurt) the predicted value has no modality positively
    # driving it, regardless of how large the margin between the (all non-positive) candidates is.
    winner = np.where(top1 <= 0, np.int8(NO_DOMINANT_MODALITY), winner)

    (quantized_margin,), margin_scale, margin_offset = quantize_i16(margin)

    output_dir.mkdir(parents=True, exist_ok=True)
    winner_path = output_dir / f"{run_id}_modality_winner.i8"
    margin_path = output_dir / f"{run_id}_modality_margin.i16"
    winner.tofile(winner_path)
    quantized_margin.tofile(margin_path)

    modalities_order = [source_by_model[name] for name in model_modalities]
    manifest = {
        "subject": run.key.subject,
        "run": run.key.id,
        "dataset": dataset,
        "condition": condition,
        "fold": fold,
        "checkpoint": str(_checkpoint_path(config, condition, fold)),
        "method": "per_instant_modality_shapley",
        "provenance_note": (
            "Per-(timepoint,vertex) Shapley attribution of the model's OWN PREDICTED BOLD VALUE "
            "across the 4 input modalities, computed independently at each vertex/TR from "
            f"{len(coalitions)} masked forward passes over this excerpt. This is NOT the paper's "
            "headline Shapley numbers: explainability.run_shapley_modality explains held-out "
            "prediction ACCURACY (vertex-wise correlation aggregated over the whole test fold), "
            "which cannot be computed at a single timepoint. This view instead explains what the "
            "model's output value is driven by at each instant, and is expected to differ from the "
            "paper's aggregate figures accordingly."
        ),
        "modalities_order": modalities_order,
        "modality_display": {name: DISPLAY_MODALITY[name] for name in modalities_order},
        "modality_colors": {name: MODALITY_COLORS[name] for name in modalities_order},
        "coalitions": len(coalitions),
        "tr_start_index": tr_start_index,
        "tr_end_index": tr_end_index,
        "tr_end_index_convention": "exclusive (python slice), matches n_timepoints = tr_end_index - tr_start_index",
        "tr_seconds": 1.0,
        "n_timepoints": n_timepoints,
        "n_vertices": n_vertices,
        "hemisphere_convention": "left = vertices[0:10242), right = vertices[10242:20484) -- matches dialog2brain/plot_interpretability.py's _hemi_values (midpoint = n_vertices // 2)",
        "winner_dtype": "int8",
        "winner_no_dominant_sentinel": NO_DOMINANT_MODALITY,
        "winner_encoding": "index into modalities_order; -1 = no modality has a positive Shapley contribution to the predicted value at this (TR, vertex)",
        "winner_byte_order": "little",
        "winner_layout": "row-major, TR-major: flat index = tr_index * n_vertices + vertex_index",
        "margin_dtype": "int16",
        "margin_byte_order": "little",
        "margin_layout": "row-major, TR-major: flat index = tr_index * n_vertices + vertex_index",
        "margin_scale": margin_scale,
        "margin_offset": margin_offset,
        "margin_dequantize_formula": "float_value = int16_value * margin_scale + margin_offset",
        "margin_quantize_formula": "int16_value = round((float_value - margin_offset) / margin_scale)",
        "margin_p98": float(np.percentile(margin, 98)),
        "winner_file": winner_path.name,
        "margin_file": margin_path.name,
        "winner_file_bytes": winner_path.stat().st_size,
        "margin_file_bytes": margin_path.stat().st_size,
    }
    manifest_path = output_dir / f"{run_id}_modality_attribution_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"manifest_path": str(manifest_path), **manifest}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a per-(timepoint, vertex) dominant-modality Shapley attribution map (quantized) for the web demo."
    )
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
    result = export_attribution(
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
