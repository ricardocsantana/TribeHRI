from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .data import resolve_path
from .plot_interpretability import _mean_full_model_vertex_correlation, _robust_abs_limit, _surface_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the whole-brain mean vertexwise held-out correlation map.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--condition", default=None, help="Defaults to tribe.best_architecture.name.")
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/interpretability"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures/interpretability"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    condition = args.condition or config["tribe"]["best_architecture"]["name"]
    shapley_dir = resolve_path(config, args.input_dir) / "shapley_modality" / condition
    output_dir = resolve_path(config, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mean_r = _mean_full_model_vertex_correlation(shapley_dir)
    vmax = _robust_abs_limit(mean_r, percentile=99.0)
    output_base = output_dir / f"mean_vertex_correlation_{condition}"
    _surface_grid(
        [("Full model", mean_r)],
        output_base=output_base,
        cmap="viridis",
        vmin=0.0,
        vmax=vmax,
        symmetric=False,
        colorbar_label="Mean held-out vertex correlation (Fisher-z fold mean)",
    )
    print(f"condition={condition} mean_r={float(mean_r.mean()):.4f} vmax={vmax:.4f}")
    print(f"wrote {output_base.with_suffix('.png')}")


if __name__ == "__main__":
    main()
