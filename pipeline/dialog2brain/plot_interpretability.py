from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import ListedColormap, Normalize, to_rgb
from matplotlib.patches import Patch
from nilearn.datasets import load_fsaverage
from nilearn.plotting import plot_surf_stat_map
from nilearn.plotting.surface._matplotlib_backend import MATPLOTLIB_VIEWS

from .config import load_config
from .data import resolve_path
from .tribe_finetune import _load_network_ids


DISPLAY_MODALITY = {
    "text_without_tags": "Text",
    "audio_operator": "Operator audio",
    "audio_participant": "Participant audio",
    "video": "Video",
}

MODALITY_COLORS = {
    "text_without_tags": "#3b6fb6",
    "audio_operator": "#cf6a32",
    "audio_participant": "#2a9d78",
    "video": "#8f5bbd",
}

STATE_DISPLAY = {
    "comprehension": "Comprehension",
    "production": "Production",
    "none": "None",
    "overlap": "Overlap",
    "all": "All",
}

# Minimum winner-gradient Shapley contribution to display, as a fraction of the
# robust (99th-percentile) winning value. Values below this are hidden.
WINNER_GRADIENT_MIN_FRAC = 0.05

# Minimum Fisher-z fold-averaged held-out vertex correlation for winner-gradient
# maps. Vertices below this predictive-quality threshold are left unpainted.
DEFAULT_WINNER_GRADIENT_MIN_R = 0.15


def _fold_files(root: Path, filename: str) -> list[Path]:
    files = sorted(root.glob(f"fold-*/{filename}"))
    if not files:
        raise FileNotFoundError(f"No {filename} files found under {root}")
    return files


def _robust_abs_limit(values: np.ndarray, percentile: float = 99.0) -> float:
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    limit = float(np.nanpercentile(np.abs(finite), percentile))
    if not np.isfinite(limit) or limit <= 0:
        limit = float(np.nanmax(np.abs(finite)))
    return limit if np.isfinite(limit) and limit > 0 else 1.0


def _hemi_values(values: np.ndarray, hemi: str) -> np.ndarray:
    midpoint = values.shape[0] // 2
    return values[:midpoint] if hemi == "left" else values[midpoint:]


def _surface_grid(
    rows: list[tuple[str, np.ndarray]],
    *,
    output_base: Path,
    cmap: str | ListedColormap,
    vmin: float | None,
    vmax: float | None,
    symmetric: bool,
    threshold: float | None = None,
    colorbar_label: str | None = None,
    legend_labels: list[tuple[str, str]] | None = None,
    cbar_orientation: str = "vertical",
) -> None:
    fsaverage = load_fsaverage(mesh="fsaverage5")
    views = [("left", "lateral"), ("left", "medial"), ("right", "lateral"), ("right", "medial")]
    fig, axes = plt.subplots(
        len(rows),
        len(views),
        figsize=(10.0, 2.45 * len(rows)),
        subplot_kw={"projection": "3d"},
        gridspec_kw={"wspace": -0.08, "hspace": -0.18},
    )
    if len(rows) == 1:
        axes = np.asarray([axes])

    for row_index, (label, values) in enumerate(rows):
        for col_index, (hemi, view) in enumerate(views):
            ax = axes[row_index, col_index]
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
                threshold=threshold,
                bg_on_data=True,
            )
            ax.set_title("" if row_index else f"{hemi[0].upper()} {view}", fontsize=9, pad=0)
            if col_index == 0:
                ax.text2D(-0.10, 0.50, label, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=10)

    # A vertical colorbar label is rotated 90 deg, so a long label needs more room than
    # a short-but-wide brain row is tall and gets clipped. cbar_orientation="horizontal"
    # puts the bar under the brains (as in Zada et al.), where the label has the full
    # figure width. tight_layout is skipped in that case: it cannot lay out 3D axes
    # (it warns) and re-squeezes the reserved space.
    horizontal = cbar_orientation == "horizontal"
    if colorbar_label is not None:
        mappable = cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
        mappable.set_array([])
        if horizontal:
            fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.16)
            cax = fig.add_axes([0.33, 0.10, 0.34, 0.035])
            cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
        else:
            cbar = fig.colorbar(mappable, ax=axes.ravel().tolist(), shrink=0.72, pad=0.01)
        cbar.set_label(colorbar_label)
    if legend_labels is not None:
        handles = [Patch(facecolor=color, edgecolor="none", label=label) for label, color in legend_labels]
        fig.legend(handles=handles, loc="lower center", ncol=max(1, len(handles)), frameon=False, bbox_to_anchor=(0.5, -0.02))
    if not horizontal:
        fig.tight_layout(pad=0.25)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _rgb_surface_grid(
    rows: list[tuple[str, np.ndarray]],
    *,
    output_base: Path,
    background_rgb: tuple[float, float, float] = (0.85, 0.85, 0.85),
    legend_labels: list[tuple[str, str]] | None = None,
) -> None:
    """Render per-vertex RGB(A) surface maps.

    nilearn's public surface-plotting API only supports scalar stat maps run
    through a colormap, so continuous multi-modality color blends are built
    directly with matplotlib's ``plot_trisurf`` using the same mesh and view
    angles nilearn uses internally, and face colors are set explicitly.
    """
    fsaverage = load_fsaverage(mesh="fsaverage5")
    views = [("left", "lateral"), ("left", "medial"), ("right", "lateral"), ("right", "medial")]
    fig, axes = plt.subplots(
        len(rows),
        len(views),
        figsize=(10.0, 2.45 * len(rows)),
        subplot_kw={"projection": "3d"},
        gridspec_kw={"wspace": -0.08, "hspace": -0.18},
    )
    if len(rows) == 1:
        axes = np.asarray([axes])

    for row_index, (label, vertex_rgb) in enumerate(rows):
        for col_index, (hemi, view) in enumerate(views):
            ax = axes[row_index, col_index]
            mesh = fsaverage.inflated.parts[hemi]
            coords = mesh.coordinates - np.mean(mesh.coordinates, axis=0)
            faces = mesh.faces
            hemi_rgb = _hemi_values(vertex_rgb, hemi)
            hemi_rgb = np.where(np.isfinite(hemi_rgb), hemi_rgb, background_rgb)
            face_rgb = np.mean(hemi_rgb[faces], axis=1)
            face_rgba = np.concatenate([face_rgb, np.ones((face_rgb.shape[0], 1))], axis=1)
            face_rgba[face_rgba > 1] = 1
            face_rgba[face_rgba < 0] = 0

            elev, azim = MATPLOTLIB_VIEWS[hemi][view]
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlim(coords[:, 0].min(), coords[:, 0].max())
            ax.set_ylim(coords[:, 1].min(), coords[:, 1].max())
            ax.set_axis_off()
            collection = ax.plot_trisurf(
                coords[:, 0],
                coords[:, 1],
                coords[:, 2],
                triangles=faces,
                linewidth=0.1,
                antialiased=False,
                color="white",
            )
            ax.set_box_aspect(None, zoom=1.3)
            collection.set_facecolors(face_rgba)
            collection.set_edgecolors(face_rgba)

            ax.set_title("" if row_index else f"{hemi[0].upper()} {view}", fontsize=9, pad=0)
            if col_index == 0:
                ax.text2D(-0.10, 0.50, label, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=10)

    if legend_labels is not None:
        handles = [Patch(facecolor=color, edgecolor="none", label=label) for label, color in legend_labels]
        fig.legend(handles=handles, loc="lower center", ncol=max(1, len(handles)), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(pad=0.25)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_state_contrast(input_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    true_maps = []
    pred_maps = []
    correlations = []
    for path in _fold_files(input_dir, "contrast_maps.npz"):
        data = np.load(path)
        true_maps.append(data["true_comprehension_minus_production"])
        pred_maps.append(data["predicted_comprehension_minus_production"])
        correlations.append(float(data["map_correlation"][0]))
    return np.stack(true_maps), np.stack(pred_maps), np.asarray(correlations, dtype=np.float32)


def _load_shapley(input_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    maps = []
    modalities = None
    for path in _fold_files(input_dir, "shapley_maps.npz"):
        data = np.load(path)
        current = data["modalities"].astype(str)
        if modalities is None:
            modalities = current
        elif list(modalities) != list(current):
            raise ValueError(f"Modality order mismatch in {path}")
        maps.append(data["shapley"])
    assert modalities is not None
    return np.stack(maps), modalities


def _load_singleton_scores(input_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load each modality's own (other modalities masked) vertex correlation per fold."""
    maps = []
    modalities = None
    for path in _fold_files(input_dir, "shapley_maps.npz"):
        data = np.load(path)
        current = data["modalities"].astype(str)
        if modalities is None:
            modalities = current
        elif list(modalities) != list(current):
            raise ValueError(f"Modality order mismatch in {path}")
        maps.append(data["singleton_scores"])
    assert modalities is not None
    return np.stack(maps), modalities


def _load_full_model_vertex_correlations(input_dir: Path) -> np.ndarray:
    maps = []
    for path in _fold_files(input_dir, "shapley_maps.npz"):
        data = np.load(path)
        if "full_model_vertex_correlation" not in data:
            raise KeyError(f"{path} does not contain full_model_vertex_correlation")
        maps.append(data["full_model_vertex_correlation"])
    return np.stack(maps)


def _fisher_mean_folds(fold_values: np.ndarray) -> np.ndarray:
    """Fisher-z average correlations across the fold axis (axis 0), elementwise."""
    clipped = np.clip(fold_values, -0.999999, 0.999999)
    return np.tanh(np.nanmean(np.arctanh(clipped), axis=0))


def _mean_full_model_vertex_correlation(input_dir: Path) -> np.ndarray:
    return _fisher_mean_folds(_load_full_model_vertex_correlations(input_dir)).astype(np.float32)


def _state_group_scores(shapley_dir: Path, states: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fisher-z fold-averaged single-modality score per state: {state: (n_modalities, n_vertices)}."""
    scores = {}
    modalities_ref = None
    for state in states:
        state_dir = shapley_dir if state == "all" else shapley_dir / f"state-{state}"
        fold_scores, modalities = _load_singleton_scores(state_dir)
        if modalities_ref is None:
            modalities_ref = modalities
        elif list(modalities_ref) != list(modalities):
            raise ValueError(f"Modality order mismatch for state {state!r} in {state_dir}")
        scores[state] = _fisher_mean_folds(fold_scores).astype(np.float32)
    assert modalities_ref is not None
    return scores, modalities_ref


def _plot_highest_scoring_by_state(shapley_dir: Path, output_dir: Path, states: list[str]) -> None:
    state_scores, modalities = _state_group_scores(shapley_dir, states)
    rows = []
    for state in states:
        group_score = state_scores[state]
        finite = np.where(np.isfinite(group_score), group_score, -np.inf)
        winner = np.argmax(finite, axis=0)
        winner_value = np.max(finite, axis=0)
        label_map = np.where(winner_value > 0, winner + 1, 0).astype(np.float32)
        rows.append((STATE_DISPLAY.get(state, state), label_map))

    categorical = ListedColormap(["#d7d7d7", *[MODALITY_COLORS.get(item, "#333333") for item in modalities]])
    _surface_grid(
        rows,
        output_base=output_dir / "highest_scoring_modality_by_state",
        cmap=categorical,
        vmin=0.0,
        vmax=float(len(modalities)),
        symmetric=False,
        threshold=0.5,
        legend_labels=[(DISPLAY_MODALITY.get(item, item), MODALITY_COLORS.get(item, "#333333")) for item in modalities],
    )


def _plot_modality_interplay_by_state(shapley_dir: Path, output_dir: Path, states: list[str]) -> None:
    state_scores, modalities = _state_group_scores(shapley_dir, states)
    palette = np.array([to_rgb(MODALITY_COLORS.get(item, "#333333")) for item in modalities])

    rows = []
    for state in states:
        group_score = state_scores[state]  # (n_modalities, n_vertices)
        finite_score = np.where(np.isfinite(group_score), group_score, 0.0)
        # Subtract each vertex's weakest modality (mirrors the paper's approach of
        # substracting the smallest of the contributions for readability) so a
        # vertex where every modality scores similarly reads as background gray
        # rather than an arbitrary blend, and only positive relative contributions
        # drive the color.
        relative = np.clip(finite_score - finite_score.min(axis=0, keepdims=True), 0.0, None)
        weight_sum = relative.sum(axis=0, keepdims=True)
        weights = np.divide(relative, weight_sum, out=np.zeros_like(relative), where=weight_sum > 1e-8)
        vertex_rgb = weights.T @ palette  # (n_vertices, 3)
        no_signal = weight_sum[0] <= 1e-8
        vertex_rgb[no_signal] = np.array([0.85, 0.85, 0.85])
        rows.append((STATE_DISPLAY.get(state, state), vertex_rgb.astype(np.float32)))

    _rgb_surface_grid(
        rows,
        output_base=output_dir / "modality_interplay_by_state",
        legend_labels=[(DISPLAY_MODALITY.get(item, item), MODALITY_COLORS.get(item, "#333333")) for item in modalities],
    )


def _plot_singleton_scores_by_state(shapley_dir: Path, output_dir: Path, states: list[str]) -> None:
    """One continuous heatmap per modality (rows = states), each vertex showing only
    that modality's own (others-masked) score -- not normalized against the other
    three. Unlike the winner map or the interplay blend, a weak-but-real modality
    (e.g. text) is not forced to compete against stronger ones for the same pixel,
    so it can still show a positive, spatially broad signal here even though it
    never wins a head-to-head comparison.
    """
    state_scores, modalities = _state_group_scores(shapley_dir, states)
    all_positive = np.concatenate(
        [np.where(state_scores[state][i] > 0, state_scores[state][i], np.nan) for state in states for i in range(len(modalities))]
    )
    vmax = _robust_abs_limit(all_positive, percentile=99.0)

    for index, modality in enumerate(modalities):
        rows = [(STATE_DISPLAY.get(state, state), state_scores[state][index]) for state in states]
        _surface_grid(
            rows,
            output_base=output_dir / f"singleton_score_by_state_{modality}",
            cmap="viridis",
            vmin=0.0,
            vmax=vmax,
            symmetric=False,
            colorbar_label=f"{DISPLAY_MODALITY.get(modality, modality)} vertex correlation (Fisher-z fold mean)",
        )


def _plot_state_contrast(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    true_maps, pred_maps, correlations = _load_state_contrast(input_dir)
    true_mean = np.nanmean(true_maps, axis=0).astype(np.float32)
    pred_mean = np.nanmean(pred_maps, axis=0).astype(np.float32)
    limit = _robust_abs_limit(np.r_[true_mean, pred_mean])
    _surface_grid(
        [
            ("Observed", true_mean),
            ("Predicted", pred_mean),
        ],
        output_base=output_dir / "state_contrast_surfaces",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        symmetric=True,
        colorbar_label="Comprehension - production",
    )
    np.savez_compressed(
        output_dir / "state_contrast_group_maps.npz",
        true_comprehension_minus_production=true_mean,
        predicted_comprehension_minus_production=pred_mean,
        fold_map_correlations=correlations,
    )
    return {
        "state_contrast_fold_r_mean": float(np.nanmean(correlations)),
        "state_contrast_fold_r_sem": float(np.nanstd(correlations, ddof=1) / np.sqrt(len(correlations))),
        "state_contrast_folds": int(len(correlations)),
    }


def _broadcast_network_means(values: np.ndarray, network_ids: np.ndarray) -> np.ndarray:
    """Replace each vertex's value with the mean value of its Yeo17 network.

    Network id 0 (medial wall / unassigned) is left as NaN.
    """
    out = np.full_like(values, np.nan, dtype=np.float32)
    for network in np.unique(network_ids):
        if int(network) == 0:
            continue
        mask = network_ids == network
        out[mask] = np.nanmean(values[mask])
    return out


def _plot_shapley(
    input_dir: Path,
    output_dir: Path,
    network_ids: np.ndarray | None,
    *,
    winner_gradient_min_r: float,
) -> dict[str, Any]:
    fold_maps, modalities = _load_shapley(input_dir)
    mean_maps = np.nanmean(fold_maps, axis=0).astype(np.float32)
    mean_vertex_r = _mean_full_model_vertex_correlation(input_dir)
    prediction_mask = mean_vertex_r >= winner_gradient_min_r
    finite = np.where(np.isfinite(mean_maps), mean_maps, -np.inf)
    winner = np.argmax(finite, axis=0).astype(np.int16)
    winner_value = np.max(finite, axis=0)
    winner[winner_value <= 0] = -1
    positive_limit = _robust_abs_limit(np.where(mean_maps > 0, mean_maps, np.nan), percentile=99.0)

    display_threshold = 0.0

    rows = []
    network_grid_rows = []
    for index, modality in enumerate(modalities):
        # Whole-brain positive contribution for this modality (not masked to the
        # vertices where it wins), so a modality still shows where it helps even
        # when another modality dominates.
        values = np.where(mean_maps[index] > 0, mean_maps[index], 0.0).astype(np.float32)
        _surface_grid(
            [(DISPLAY_MODALITY.get(modality, modality), values)],
            output_base=output_dir / f"shapley_wholebrain_{modality}",
            cmap="viridis",
            vmin=0.0,
            vmax=positive_limit,
            symmetric=False,
            threshold=display_threshold,
            colorbar_label="Shapley contribution",
        )
        positive_mean_shapley = float(np.nanmean(np.where(mean_maps[index] > 0, mean_maps[index], np.nan)))
        if network_ids is not None:
            network_signed = _broadcast_network_means(mean_maps[index], network_ids)
            network_values = np.where(network_signed > 0, network_signed, 0.0).astype(np.float32)
            _surface_grid(
                [(DISPLAY_MODALITY.get(modality, modality), network_values)],
                output_base=output_dir / f"shapley_wholebrain_{modality}_by_network",
                cmap="viridis",
                vmin=0.0,
                vmax=positive_limit,
                symmetric=False,
                threshold=display_threshold,
                colorbar_label="Shapley contribution (network mean)",
            )
            network_grid_rows.append(
                (positive_mean_shapley, DISPLAY_MODALITY.get(modality, modality), network_values)
            )
        rows.append(
            {
                "modality": modality,
                "display_modality": DISPLAY_MODALITY.get(modality, modality),
                "winner_vertices": int(np.sum(winner == index)),
                "suprathreshold_vertices": int(np.sum(values > display_threshold)),
                "positive_mean_shapley": positive_mean_shapley,
            }
        )

    if network_grid_rows:
        # One combined figure with a row per modality (ranked by mean positive
        # Shapley contribution, matching the ordering reported in the text) and
        # a shared color scale, so all four modalities' network-level attribution
        # can be compared in a single 4x4 (modality x hemisphere/view) panel.
        network_grid_rows.sort(key=lambda item: item[0], reverse=True)
        _surface_grid(
            [(label, values) for _, label, values in network_grid_rows],
            output_base=output_dir / "shapley_by_network_grid",
            cmap="viridis",
            vmin=0.0,
            vmax=positive_limit,
            symmetric=False,
            threshold=display_threshold,
            colorbar_label="Shapley contribution (network mean)",
        )

    _plot_shapley_overlap(
        mean_maps,
        modalities,
        output_dir / "shapley_wholebrain_overlap",
        threshold=display_threshold,
    )

    label_map = np.where(winner >= 0, winner + 1, 0).astype(np.float32)
    categorical = ListedColormap(["#d7d7d7", *[MODALITY_COLORS.get(item, "#333333") for item in modalities]])
    _surface_grid(
        [("Top modality", label_map)],
        output_base=output_dir / "shapley_winner_surfaces",
        cmap=categorical,
        vmin=0.0,
        vmax=float(len(modalities)),
        symmetric=False,
        threshold=0.5,
        legend_labels=[(DISPLAY_MODALITY.get(item, item), MODALITY_COLORS.get(item, "#333333")) for item in modalities],
    )
    masked_winner_values = np.where(prediction_mask & (winner_value > 0), winner_value, np.nan)
    winner_gradient_limit = _robust_abs_limit(masked_winner_values, percentile=99.0)
    _plot_shapley_winner_gradient(
        mean_maps,
        modalities,
        output_dir / "shapley_winner_gradient_surfaces",
        vmax=winner_gradient_limit,
        prediction_mask=prediction_mask,
    )

    if network_ids is not None:
        heatmap = []
        network_labels = []
        network_values_list = []
        for network in sorted(np.unique(network_ids).tolist()):
            if int(network) == 0:
                continue
            mask = network_ids == network
            heatmap.append([float(np.nanmean(mean_maps[index, mask])) for index in range(len(modalities))])
            network_labels.append(str(int(network)))
            network_values_list.append(int(network))
        heatmap_arr = np.asarray(heatmap, dtype=np.float32)

        # Winner-by-network: pick the modality with the highest network-mean
        # Shapley value per network, then paint every vertex in that network
        # with the winning modality's color (mirrors shapley_winner_surfaces,
        # but voted at the network level instead of per vertex).
        network_winner = np.argmax(heatmap_arr, axis=1)
        network_winner_value = np.max(heatmap_arr, axis=1)
        network_label_map = np.zeros(mean_maps.shape[1], dtype=np.float32)
        for net_index, network in enumerate(network_values_list):
            mask = network_ids == network
            network_label_map[mask] = network_winner[net_index] + 1 if network_winner_value[net_index] > 0 else 0
        _surface_grid(
            [("Top modality", network_label_map)],
            output_base=output_dir / "shapley_winner_surfaces_by_network",
            cmap=categorical,
            vmin=0.0,
            vmax=float(len(modalities)),
            symmetric=False,
            threshold=0.5,
            legend_labels=[(DISPLAY_MODALITY.get(item, item), MODALITY_COLORS.get(item, "#333333")) for item in modalities],
        )

        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        span = _robust_abs_limit(heatmap_arr, percentile=100)
        image = ax.imshow(heatmap_arr, cmap="RdBu_r", vmin=-span, vmax=span, aspect="auto")
        ax.set_xticks(np.arange(len(modalities)), [DISPLAY_MODALITY.get(item, item) for item in modalities], rotation=30, ha="right")
        ax.set_yticks(np.arange(len(network_labels)), network_labels)
        ax.set_xlabel("Modality")
        ax.set_ylabel("Yeo17 network")
        ax.set_title("Mean Shapley contribution by network")
        fig.colorbar(image, ax=ax, label="Correlation Shapley value")
        fig.tight_layout()
        fig.savefig(output_dir / "shapley_network_heatmap.png", dpi=300, bbox_inches="tight")
        fig.savefig(output_dir / "shapley_network_heatmap.pdf", bbox_inches="tight")
        plt.close(fig)

    _write_rows(output_dir / "shapley_winner_summary.csv", rows)
    np.savez_compressed(
        output_dir / "shapley_group_maps.npz",
        modalities=modalities,
        mean_shapley=mean_maps,
        winner_modality_index=winner,
    )
    return {
        "shapley_folds": int(fold_maps.shape[0]),
        "shapley_modalities": ",".join(modalities.tolist()),
        "winner_gradient_min_vertex_r": float(winner_gradient_min_r),
        "winner_gradient_visible_vertices": int(np.sum(prediction_mask)),
        "winner_gradient_total_vertices": int(prediction_mask.size),
    }


def _winner_label_map(fold_maps: np.ndarray) -> np.ndarray:
    mean_maps = np.nanmean(fold_maps, axis=0).astype(np.float32)
    finite = np.where(np.isfinite(mean_maps), mean_maps, -np.inf)
    winner = np.argmax(finite, axis=0).astype(np.int16)
    winner_value = np.max(finite, axis=0)
    winner[winner_value <= 0] = -1
    return np.where(winner >= 0, winner + 1, 0).astype(np.float32)


def _winner_gradient_rgb(
    mean_maps: np.ndarray,
    modalities: np.ndarray,
    *,
    vmax: float,
    prediction_mask: np.ndarray | None = None,
    background_rgb: tuple[float, float, float] = (0.86, 0.86, 0.86),
    min_alpha: float = 0.25,
) -> np.ndarray:
    """Color each vertex by its winning modality, with intensity set by its Shapley value."""
    finite = np.where(np.isfinite(mean_maps), mean_maps, -np.inf)
    winner = np.argmax(finite, axis=0).astype(np.int16)
    winner_value = np.max(finite, axis=0)
    winner[winner_value <= 0] = -1

    threshold = max(float(vmax) * WINNER_GRADIENT_MIN_FRAC, 1e-8)
    denom = max(float(vmax) - threshold, 1e-8)
    active = winner >= 0
    if prediction_mask is not None:
        if prediction_mask.shape[0] != mean_maps.shape[1]:
            raise ValueError("prediction_mask must have one value per vertex")
        active &= prediction_mask
    alpha = np.zeros_like(winner_value, dtype=np.float32)
    alpha[active] = min_alpha + (1.0 - min_alpha) * np.clip((winner_value[active] - threshold) / denom, 0.0, 1.0)

    background = np.asarray(background_rgb, dtype=np.float32)
    palette = np.asarray([to_rgb(MODALITY_COLORS.get(item, "#333333")) for item in modalities], dtype=np.float32)
    vertex_rgb = np.tile(background, (mean_maps.shape[1], 1))
    safe_winner = np.clip(winner, 0, len(modalities) - 1)
    winner_rgb = palette[safe_winner]
    vertex_rgb[active] = background * (1.0 - alpha[active, None]) + winner_rgb[active] * alpha[active, None]
    return vertex_rgb.astype(np.float32)


def _shapley_overlap_rgb(
    mean_maps: np.ndarray,
    modalities: np.ndarray,
    *,
    threshold: float,
    background_rgb: tuple[float, float, float] = (0.86, 0.86, 0.86),
    min_alpha: float = 0.35,
) -> np.ndarray:
    """Average the flat colors of every suprathreshold modality at each vertex
    (order-independent, unlike sequential alpha-over), with opacity scaled by how
    many modalities are simultaneously active there. A vertex where only one
    modality passes threshold shows as a light tint of that modality's color; a
    vertex where all four pass shows as a fully opaque blend of all four."""
    n_modalities = len(modalities)
    active = mean_maps > threshold  # (n_modalities, n_vertices)
    palette = np.asarray([to_rgb(MODALITY_COLORS.get(m, "#333333")) for m in modalities], dtype=np.float32)
    counts = active.sum(axis=0).astype(np.float32)
    color_sum = np.einsum("mv,mc->vc", active.astype(np.float32), palette)
    safe_counts = np.where(counts > 0, counts, 1.0)
    mean_color = color_sum / safe_counts[:, None]

    alpha = np.zeros_like(counts)
    has_any = counts > 0
    if n_modalities > 1:
        alpha[has_any] = min_alpha + (1.0 - min_alpha) * (counts[has_any] - 1.0) / (n_modalities - 1.0)
    else:
        alpha[has_any] = 1.0

    background = np.asarray(background_rgb, dtype=np.float32)
    vertex_rgb = background * (1.0 - alpha[:, None]) + mean_color * alpha[:, None]
    return vertex_rgb.astype(np.float32)


def _plot_shapley_overlap(
    mean_maps: np.ndarray,
    modalities: np.ndarray,
    output_base: Path,
    *,
    threshold: float,
) -> None:
    _rgb_surface_grid(
        [("Modality overlap", _shapley_overlap_rgb(mean_maps, modalities, threshold=threshold))],
        output_base=output_base,
        legend_labels=[(DISPLAY_MODALITY.get(item, item), MODALITY_COLORS.get(item, "#333333")) for item in modalities],
    )


def _plot_shapley_winner_gradient(
    mean_maps: np.ndarray,
    modalities: np.ndarray,
    output_base: Path,
    *,
    vmax: float,
    prediction_mask: np.ndarray | None = None,
    label: str = "Top modality",
) -> None:
    _rgb_surface_grid(
        [(label, _winner_gradient_rgb(mean_maps, modalities, vmax=vmax, prediction_mask=prediction_mask))],
        output_base=output_base,
        legend_labels=[(DISPLAY_MODALITY.get(item, item), MODALITY_COLORS.get(item, "#333333")) for item in modalities],
    )


def _plot_shapley_winner_by_state(shapley_dir: Path, output_dir: Path, states: list[str]) -> None:
    rows = []
    modalities_ref = None
    for state in states:
        state_dir = shapley_dir if state == "all" else shapley_dir / f"state-{state}"
        fold_maps, modalities = _load_shapley(state_dir)
        if modalities_ref is None:
            modalities_ref = modalities
        elif list(modalities_ref) != list(modalities):
            raise ValueError(f"Modality order mismatch for state {state!r} in {state_dir}")
        rows.append((STATE_DISPLAY.get(state, state), _winner_label_map(fold_maps)))

    assert modalities_ref is not None
    categorical = ListedColormap(["#d7d7d7", *[MODALITY_COLORS.get(item, "#333333") for item in modalities_ref]])
    _surface_grid(
        rows,
        output_base=output_dir / "shapley_winner_surfaces_by_state",
        cmap=categorical,
        vmin=0.0,
        vmax=float(len(modalities_ref)),
        symmetric=False,
        threshold=0.5,
        legend_labels=[(DISPLAY_MODALITY.get(item, item), MODALITY_COLORS.get(item, "#333333")) for item in modalities_ref],
    )


def _write_shapley_summary_by_state(shapley_dir: Path, output_dir: Path, states: list[str]) -> None:
    """Same winner_vertices/suprathreshold_vertices/positive_mean_shapley table as
    _plot_shapley's shapley_winner_summary.csv, but with a "state" column instead of
    being fixed to eval_state=all -- matching the all/comprehension/production
    breakdown used everywhere else in the paper."""
    rows = []
    for state in states:
        state_dir = shapley_dir if state == "all" else shapley_dir / f"state-{state}"
        fold_maps, modalities = _load_shapley(state_dir)
        mean_maps = np.nanmean(fold_maps, axis=0).astype(np.float32)
        finite = np.where(np.isfinite(mean_maps), mean_maps, -np.inf)
        winner = np.argmax(finite, axis=0).astype(np.int16)
        winner_value = np.max(finite, axis=0)
        winner[winner_value <= 0] = -1
        display_threshold = 0.0
        for index, modality in enumerate(modalities):
            values = np.where(mean_maps[index] > 0, mean_maps[index], 0.0).astype(np.float32)
            rows.append(
                {
                    "state": state,
                    "modality": modality,
                    "display_modality": DISPLAY_MODALITY.get(modality, modality),
                    "winner_vertices": int(np.sum(winner == index)),
                    "suprathreshold_vertices": int(np.sum(values > display_threshold)),
                    "positive_mean_shapley": float(np.nanmean(np.where(mean_maps[index] > 0, mean_maps[index], np.nan))),
                }
            )
    _write_rows(output_dir / "shapley_winner_summary_by_state.csv", rows)


def _plot_shapley_winner_gradient_by_state(
    shapley_dir: Path,
    output_dir: Path,
    states: list[str],
    *,
    winner_gradient_min_r: float,
) -> None:
    mean_by_state = []
    modalities_ref = None
    winner_values = []
    for state in states:
        state_dir = shapley_dir if state == "all" else shapley_dir / f"state-{state}"
        fold_maps, modalities = _load_shapley(state_dir)
        if modalities_ref is None:
            modalities_ref = modalities
        elif list(modalities_ref) != list(modalities):
            raise ValueError(f"Modality order mismatch for state {state!r} in {state_dir}")
        mean_maps = np.nanmean(fold_maps, axis=0).astype(np.float32)
        prediction_mask = _mean_full_model_vertex_correlation(state_dir) >= winner_gradient_min_r
        mean_by_state.append((STATE_DISPLAY.get(state, state), mean_maps, prediction_mask))
        finite = np.where(np.isfinite(mean_maps), mean_maps, -np.inf)
        winner_values.append(np.where(prediction_mask, np.max(finite, axis=0), np.nan))

    assert modalities_ref is not None
    positive_winners = np.concatenate([np.where(values > 0, values, np.nan) for values in winner_values])
    vmax = _robust_abs_limit(positive_winners, percentile=99.0)
    rows = [
        (label, _winner_gradient_rgb(mean_maps, modalities_ref, vmax=vmax, prediction_mask=prediction_mask))
        for label, mean_maps, prediction_mask in mean_by_state
    ]
    _rgb_surface_grid(
        rows,
        output_base=output_dir / "shapley_winner_gradient_surfaces_by_state",
        legend_labels=[(DISPLAY_MODALITY.get(item, item), MODALITY_COLORS.get(item, "#333333")) for item in modalities_ref],
    )


def render_figures(
    config: dict[str, Any],
    *,
    condition: str,
    input_dir: Path,
    output_dir: Path,
    include_shapley: bool = True,
    winner_states: list[str] | None = None,
    winner_gradient_states: list[str] | None = None,
    winner_gradient_min_r: float = DEFAULT_WINNER_GRADIENT_MIN_R,
    modality_figure_states: list[str] | None = None,
    winner_summary_states: list[str] | None = None,
) -> dict[str, Any]:
    state_dir = input_dir / "state_contrast" / condition
    shapley_dir = input_dir / "shapley_modality" / condition
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = _plot_state_contrast(state_dir, output_dir)
    if include_shapley:
        summary = {
            **summary,
            **_plot_shapley(
                shapley_dir,
                output_dir,
                _load_network_ids(config),
                winner_gradient_min_r=winner_gradient_min_r,
            ),
        }
        if winner_states:
            _plot_shapley_winner_by_state(shapley_dir, output_dir, winner_states)
        if winner_gradient_states:
            _plot_shapley_winner_gradient_by_state(
                shapley_dir,
                output_dir,
                winner_gradient_states,
                winner_gradient_min_r=winner_gradient_min_r,
            )
        if winner_summary_states:
            _write_shapley_summary_by_state(shapley_dir, output_dir, winner_summary_states)
        if modality_figure_states:
            _plot_highest_scoring_by_state(shapley_dir, output_dir, modality_figure_states)
            _plot_modality_interplay_by_state(shapley_dir, output_dir, modality_figure_states)
            _plot_singleton_scores_by_state(shapley_dir, output_dir, modality_figure_states)
    _write_rows(output_dir / "figure_summary.csv", [summary])
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render dialog2brain interpretability paper figures.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--condition", default=None)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/interpretability"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures/interpretability"))
    parser.add_argument("--state-only", action="store_true")
    parser.add_argument("--winner-by-state", action="store_true", help="Also render a winner-modality grid split by eval state (one row per state).")
    parser.add_argument(
        "--winner-states",
        default="comprehension,production,none,overlap,all",
        help="Comma-separated eval states to include when --winner-by-state is set.",
    )
    parser.add_argument(
        "--winner-gradient-by-state",
        action="store_true",
        help="Also render a winner-modality grid whose color intensity is scaled by the winning Shapley contribution.",
    )
    parser.add_argument(
        "--winner-gradient-states",
        default="all,comprehension,production",
        help="Comma-separated eval states to include when --winner-gradient-by-state is set.",
    )
    parser.add_argument(
        "--winner-gradient-min-r",
        type=float,
        default=DEFAULT_WINNER_GRADIENT_MIN_R,
        help="Minimum Fisher-z fold-averaged held-out vertex correlation to paint in winner-gradient maps.",
    )
    parser.add_argument(
        "--winner-summary-by-state",
        action="store_true",
        help="Also write shapley_winner_summary_by_state.csv, splitting winner_vertices/suprathreshold_vertices/positive_mean_shapley by eval state.",
    )
    parser.add_argument(
        "--winner-summary-states",
        default="all,comprehension,production",
        help="Comma-separated eval states to include when --winner-summary-by-state is set.",
    )
    parser.add_argument(
        "--modality-figures-by-state",
        action="store_true",
        help="Also render highest-scoring-modality and modality-interplay grids split by eval state (Fisher-z fold averaged single-modality scores).",
    )
    parser.add_argument(
        "--modality-figure-states",
        default="comprehension,production,none,overlap,all",
        help="Comma-separated eval states to include when --modality-figures-by-state is set.",
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    condition = args.condition or config["tribe"]["best_architecture"]["name"]
    winner_states = [item.strip() for item in args.winner_states.split(",") if item.strip()] if args.winner_by_state else None
    winner_gradient_states = (
        [item.strip() for item in args.winner_gradient_states.split(",") if item.strip()]
        if args.winner_gradient_by_state
        else None
    )
    modality_figure_states = (
        [item.strip() for item in args.modality_figure_states.split(",") if item.strip()]
        if args.modality_figures_by_state
        else None
    )
    winner_summary_states = (
        [item.strip() for item in args.winner_summary_states.split(",") if item.strip()]
        if args.winner_summary_by_state
        else None
    )
    summary = render_figures(
        config,
        condition=condition,
        input_dir=resolve_path(config, args.input_dir),
        output_dir=resolve_path(config, args.output_dir),
        include_shapley=not args.state_only,
        winner_states=winner_states,
        winner_gradient_states=winner_gradient_states,
        winner_gradient_min_r=args.winner_gradient_min_r,
        modality_figure_states=modality_figure_states,
        winner_summary_states=winner_summary_states,
    )
    print(summary)


if __name__ == "__main__":
    main()
