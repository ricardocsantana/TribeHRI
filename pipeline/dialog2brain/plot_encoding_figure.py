"""Main encoding figure: significant group encoding maps + GT prod/comp contrast
+ per-Yeo17-network production/comprehension barplot.

Consumes ``subject_vertex_maps.npz`` (from ``dialog2brain.subject_vertex_maps``),
which holds per-subject ``(n_subjects, n_vertices)`` maps in fsaverage5 space.

Three outputs (assemble into the final composite in the paper):

* ``encoding_map`` — top-left. Group encoding r, thresholded by the vertex-wise
  across-subject t-test (Fisher-z, one-sided r>0, BH-FDR), rendered in the four
  standard views. Non-significant vertices are set to NaN so nilearn leaves them
  as background — the boolean-mask equivalent of a scalar threshold.
* ``contrast_map`` — top-right. Ground-truth comprehension-minus-production BOLD
  contrast, thresholded by a two-sided paired t-test (one-sample t on the
  per-subject difference), diverging colormap, its own symmetric colorbar so it
  is never read on the encoding scale.
* ``yeo17_barplot`` — bottom. Per-network encoding r (Yeo17), production vs
  comprehension. Bars are the across-subject mean of each subject's within-network
  Fisher-mean r — i.e. correlate vertex-wise, then Fisher-z average (metric A),
  the same quantity as the maps above. Error bars are SEM across subjects.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize

from .config import load_config
from .metrics import fisher_mean
from .plot_interpretability import _robust_abs_limit, _surface_grid
from .tribe_finetune import _load_network_ids
from .vertex_stats import vertex_group_ttest

# Canonical Yeo-2011 17-network order (Schaefer/Kong naming). VERIFY against the
# stage-11 build (11_build_yeo17_mapping) if that used a different ordering;
# override with --network-labels a,b,c,... if needed.
YEO17_LABELS = [
    "VisCent", "VisPeri", "SomMotA", "SomMotB", "DorsAttnA", "DorsAttnB",
    "SalVentAttnA", "SalVentAttnB", "LimbicA", "LimbicB", "ContA", "ContB",
    "ContC", "DefaultA", "DefaultB", "DefaultC", "TempPar",
]

PROD_COLOR = "#3b6fb6"
COMP_COLOR = "#cf6a32"


def _mask_nonsignificant(values: np.ndarray, significant: np.ndarray) -> np.ndarray:
    out = values.astype(np.float64).copy()
    out[~significant] = np.nan
    return out


def _per_network_fisher(r_map: np.ndarray, network_ids: np.ndarray, n_networks: int = 17) -> np.ndarray:
    """(V,) r map -> (n_networks,) Fisher-mean r, networks 1..n_networks (0 = wall)."""
    return np.array([fisher_mean(r_map[network_ids == net]) for net in range(1, n_networks + 1)])


def _network_mean_sem(
    subject_maps: dict[str, np.ndarray],
    network_ids: np.ndarray,
    labels: list[str],
    state: str = "all",
) -> tuple[np.ndarray, np.ndarray]:
    """Across-participant mean and SEM of within-network Fisher-mean r."""
    per_subject = np.stack(
        [_per_network_fisher(m, network_ids, len(labels)) for m in subject_maps[f"corr__{state}"]]
    )
    mean = np.nanmean(per_subject, axis=0)
    sem = np.nanstd(per_subject, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(per_subject), axis=0))
    return mean, sem


def _draw_network_bars(ax, mean: np.ndarray, sem: np.ndarray, labels: list[str]) -> None:
    order = np.argsort(mean)[::-1]  # strongest first -- the ranking is the point
    x = np.arange(len(labels))
    ax.bar(x, mean[order], 0.75, yerr=sem[order], color=COMP_COLOR, capsize=1.5, error_kw={"lw": 0.6})
    ax.set_xticks(x)
    ax.set_xticklabels([labels[i] for i in order], rotation=90, fontsize=5.5)
    ax.set_ylabel("encoding $r$", fontsize=7)
    ax.tick_params(axis="y", labelsize=6)
    ax.axhline(0, color="0.6", lw=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _barplot(
    subject_maps: dict[str, np.ndarray],
    network_ids: np.ndarray,
    labels: list[str],
    output_base: Path,
) -> None:
    """Standalone all-timepoint per-network barplot (single-column width)."""
    mean, sem = _network_mean_sem(subject_maps, network_ids, labels, state="all")
    fig, ax = plt.subplots(figsize=(3.4, 2.0), dpi=300, layout="constrained")
    _draw_network_bars(ax, mean, sem, labels)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _draw_surface_2x2(fig, subfig_spec, values: np.ndarray, *, cmap, vmin, vmax, symmetric, cbar_label: str) -> None:
    """Four standard views as a 2x2 block, so it stays legible at column width."""
    from nilearn.datasets import load_fsaverage
    from nilearn.plotting import plot_surf_stat_map

    from .plot_interpretability import _hemi_values

    fsaverage = load_fsaverage(mesh="fsaverage5")
    views = [("left", "lateral"), ("right", "lateral"), ("left", "medial"), ("right", "medial")]
    inner = subfig_spec.subgridspec(2, 2, wspace=-0.10, hspace=-0.22)
    for index, (hemi, view) in enumerate(views):
        ax = fig.add_subplot(inner[index // 2, index % 2], projection="3d")
        plot_surf_stat_map(
            fsaverage.inflated.parts[hemi],
            stat_map=_hemi_values(values, hemi),
            hemi=hemi,
            view=view,
            axes=ax,
            figure=fig,
            cmap=cmap,
            colorbar=False,
            vmin=vmin,
            vmax=vmax,
            symmetric_cbar=symmetric,
            bg_on_data=True,
        )
    mappable = cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(
        mappable,
        ax=[fig.axes[i] for i in range(len(fig.axes) - 4, len(fig.axes))],
        orientation="horizontal",
        fraction=0.055,
        pad=0.02,
        shrink=0.6,
    )
    cbar.set_label(cbar_label, fontsize=6)
    cbar.ax.tick_params(labelsize=5.5)


def _composite_figure(
    enc_values: np.ndarray,
    contrast_values: np.ndarray,
    subject_maps: dict[str, np.ndarray],
    network_ids: np.ndarray,
    labels: list[str],
    output_base: Path,
    *,
    enc_vmax: float,
    contrast_limit: float,
) -> None:
    """Single-column composite: encoding map, GT contrast, per-network bars, stacked."""
    fig = plt.figure(figsize=(3.4, 6.4), dpi=300)
    gridspec = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 0.95], hspace=0.30)

    _draw_surface_2x2(
        fig, gridspec[0], enc_values,
        cmap="inferno", vmin=0.0, vmax=enc_vmax, symmetric=False,
        cbar_label="encoding $r$ (FDR $q<0.05$)",
    )
    _draw_surface_2x2(
        fig, gridspec[1], contrast_values,
        cmap="seismic", vmin=-contrast_limit, vmax=contrast_limit, symmetric=True,
        cbar_label="comprehension $-$ production (SD)",
    )
    ax_bars = fig.add_subplot(gridspec[2])
    mean, sem = _network_mean_sem(subject_maps, network_ids, labels, state="all")
    _draw_network_bars(ax_bars, mean, sem, labels)

    for spec, letter in zip(gridspec, "abc"):
        bbox = spec.get_position(fig)
        fig.text(0.01, bbox.y1, f"({letter})", fontsize=9, fontweight="bold", va="top", ha="left")

    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_figure(
    condition_dir: Path,
    config: dict,
    output_dir: Path,
    *,
    alpha: float = 0.05,
    fdr_method: str = "bh",
    enc_vmax: float | None = None,
    labels: list[str] | None = None,
) -> dict[str, int]:
    data = np.load(condition_dir / "subject_vertex_maps.npz", allow_pickle=False)
    subject_maps = {k: data[k] for k in data.files}
    network_ids = _load_network_ids(config)
    if network_ids is None:
        raise RuntimeError("Yeo17 network ids (paths.yeo17_network_ids) could not be loaded")
    cortex = network_ids != 0
    labels = labels or YEO17_LABELS

    # --- Panel A: encoding (one-sided r > 0) ---
    enc = vertex_group_ttest(
        subject_maps["corr__all"], mask=cortex, correlations=True, alternative="greater",
        method=fdr_method, alpha=alpha,
    )
    enc_disp = _mask_nonsignificant(enc.mean_value, enc.significant)
    vmax = enc_vmax if enc_vmax is not None else float(np.nanpercentile(enc_disp, 99)) if enc.n_significant else 0.1
    _surface_grid(
        [("Encoding r (FDR)", enc_disp)],
        output_base=output_dir / "encoding_map",
        # vmin=0 so the FDR mask is the *only* threshold in the panel: a colour
        # floor above 0 would clamp small-but-significant vertices to the bottom
        # of the scale and make them read as non-significant.
        cmap="inferno", vmin=0.0, vmax=vmax, symmetric=False,
        colorbar_label="encoding performance (r, FDR corrected)",
        cbar_orientation="horizontal",
    )

    # --- Panel B: GT comp - prod contrast (two-sided paired) ---
    contrast = vertex_group_ttest(
        subject_maps["true_comp_minus_prod"], mask=cortex, correlations=False, alternative="two-sided",
        method=fdr_method, alpha=alpha,
    )
    contrast_disp = _mask_nonsignificant(contrast.mean_value, contrast.significant)
    limit = _robust_abs_limit(contrast_disp)
    _surface_grid(
        [("Comp − Prod (FDR)", contrast_disp)],
        output_base=output_dir / "contrast_map",
        cmap="seismic", vmin=-limit, vmax=limit, symmetric=True,
        colorbar_label="comprehension − production (z-scored BOLD, SD)",
        cbar_orientation="horizontal",
    )

    # --- Panel C: Yeo17 all-timepoint barplot ---
    _barplot(subject_maps, network_ids, labels, output_dir / "yeo17_barplot")

    # --- Single-column composite of all three panels, stacked ---
    _composite_figure(
        enc_disp, contrast_disp, subject_maps, network_ids, labels,
        output_dir / "encoding_composite",
        enc_vmax=vmax, contrast_limit=limit,
    )

    # Written to disk so the figure caption's significance counts are
    # reproducible rather than scraped from a job log.
    stats_summary = {
        "n_subjects": int(subject_maps["corr__all"].shape[0]),
        "alpha": alpha,
        "fdr_method": fdr_method,
        "encoding_test": "one-sample t across subjects on Fisher-z r, one-sided (r>0)",
        "encoding_vertices_tested": int(enc.tested.sum()),
        "encoding_significant": enc.n_significant,
        "encoding_significant_pct": round(100.0 * enc.n_significant / max(int(enc.tested.sum()), 1), 1),
        "contrast_test": "one-sample t across subjects on per-subject comp-prod difference, two-sided",
        "contrast_vertices_tested": int(contrast.tested.sum()),
        "contrast_significant": contrast.n_significant,
        "contrast_significant_pct": round(100.0 * contrast.n_significant / max(int(contrast.tested.sum()), 1), 1),
    }
    # Per-network all-timepoint means from the *same* subject-level maps that panel
    # (c) plots, so the numbers quoted in the text cannot drift from the figure.
    net_mean, net_sem = _network_mean_sem(subject_maps, network_ids, labels, state="all")
    order = np.argsort(net_mean)[::-1]
    stats_summary["yeo17_all_timepoints"] = [
        {"network": labels[i], "network_id": int(i + 1), "r": round(float(net_mean[i]), 4), "sem": round(float(net_sem[i]), 4)}
        for i in order
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "vertex_stats.json").write_text(json.dumps(stats_summary, indent=2) + "\n")
    return stats_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Main encoding figure (maps + Yeo17 barplot).")
    parser.add_argument("--condition-dir", type=Path, default=Path("outputs/tribe_finetune/full_train_dual_token_speaker_state_supervised"))
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to <condition-dir>/figure.")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--fdr-method", choices=["bh", "by"], default="bh")
    parser.add_argument("--enc-vmax", type=float, default=None, help="Fixed encoding colorbar max (default: 99th pct of significant).")
    parser.add_argument("--network-labels", default=None, help="Comma-separated override for the 17 Yeo network names.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = args.output_dir or args.condition_dir / "figure"
    labels = args.network_labels.split(",") if args.network_labels else None
    summary = make_figure(
        args.condition_dir, config, output_dir,
        alpha=args.alpha, fdr_method=args.fdr_method, enc_vmax=args.enc_vmax, labels=labels,
    )
    print(f"figure -> {output_dir}  " + "  ".join(f"{k}={v}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
