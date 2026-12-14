#!/usr/bin/env python
"""Surface renders of the Yeo-17 network contrasts, for the artifact figures.

Each Yeo parcel is painted with that network's *ceiling-normalised* effect (`rel` from
`outputs/yeo_contrasts/network_contrasts.csv`) -- so the picture shows what the analysis
actually tested, one value per network, rather than a vertexwise map whose apparent
localisation is bounded by the noise ceiling at every vertex.

Colour follows the job, per the data-viz method:
  * magnitude -> ONE sequential hue, light->dark, taken from the artifact's own teal accent
    rather than the method's reference blue (the method consumes the project's palette).
    Never a rainbow, and never 17 competing identity hues: an atlas key with 17 arbitrary
    colours would be decoration, and is not colourblind-safe at that cardinality.
  * identity  -> not colour at all. The three networks the argument turns on are drawn as
    boundary CONTOURS in a SINGLE hue -- the page's own rust flag colour, which is warm
    against a cool ramp and so separates from every step of it -- distinguished by LINE
    STYLE and named with direct labels in the HTML. One hue means the contour channel needs
    no categorical palette and is colourblind-safe by construction. Three identity hues over
    the ramp, one of them the ramp's own hue, was the mistake the first render made.

PNGs are written with a TRANSPARENT background and no baked-in text: the labels, legend and
colourbar live in the artifact's HTML so they stay selectable, theme-aware and accessible,
and one render works on both the light and dark surface.

    sbatch code/render_yeo_surfaces.sbatch
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from nilearn import datasets, plotting

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
YEO = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/brainai/paper_pipeline/outputs/"
           "11_build_yeo17_mapping/yeo17_fsaverage5.npy")
OUT = ROOT / "outputs" / "figures" / "surfaces"
N_PER_HEMI = 10242

# Sequential ramp in the ARTIFACT'S OWN accent, not the data-viz reference blue: the method
# is design-system-agnostic and consumes whichever palette the project supplies, and these
# figures sit inside a teal-accented page. Steps run from its --accent-soft through
# --accent-line and --accent to a darker close, so the ramp is one hue, light -> dark.
TEAL_RAMP = ["#E3EFED", "#C6DFDB", "#9CC6C1", "#6DAAA4", "#438E87", "#22766F",
             "#0E6A64", "#0A574F", "#08453F"]
SEQ = LinearSegmentedColormap.from_list("seq_teal", TEAL_RAMP)

# Signed contrasts need a diverging ramp, and the naive fix -- forcing the range symmetric
# about zero -- would throw away most of the dynamic range when the data are lopsided
# (the Shapley deltas run -0.009 to +0.031). Instead the colormap itself carries the offset:
# white is placed at whatever fraction along the range zero actually sits, so the full range
# is used AND white means zero rather than "the minimum".
WARM_RAMP = ["#7E3B2C", "#A8503A", "#C57A60", "#DFAE99", "#F2DDD3"]
# Not pure white: the panels sit on a white surface, and a zero region has to stay
# visible as cortex rather than dissolving into the page.
NEUTRAL = "#F4F2F0"


def diverging(vmin: float, vmax: float) -> LinearSegmentedColormap:
    """Rust below zero, teal above, neutral exactly at zero -- for the given range.

    Both ramps are laid out around the position zero actually occupies, so the warm side
    can be a sliver (the Shapley deltas are 22% negative) without the positive side losing
    resolution. Every stop is strictly increasing: the warm ramp stops short of zero, one
    neutral sits on it, and the teal ramp starts just past it and ends exactly at 1.
    """
    if vmin >= 0 or vmax <= 0:
        return SEQ
    zero = (0.0 - vmin) / (vmax - vmin)
    stops = [(zero * i / len(WARM_RAMP), colour) for i, colour in enumerate(WARM_RAMP)]
    stops.append((zero, NEUTRAL))
    stops += [(zero + (1 - zero) * (i + 1) / len(TEAL_RAMP), colour)
              for i, colour in enumerate(TEAL_RAMP)]
    # `zero + (1 - zero)` is not exactly 1 for every zero -- at zero = 0.1107... it comes to
    # 1.0000000000000002, and from_list rejects any last stop that is not exactly 1.  Pin both
    # ends rather than leaving the colormap hostage to which value range the data happen to
    # produce.
    stops[0] = (0.0, stops[0][1])
    stops[-1] = (1.0, stops[-1][1])
    return LinearSegmentedColormap.from_list("div_rust_teal", stops)


# One contour hue. Rust is warm against the cool ramp, so it reads over the lightest and
# darkest steps alike -- and, on the diverging maps, against the warm side too.
CONTOUR = "#6B3020"
DASH = {"auditory": (0, ())}


YEO17 = {
    1: "Visual central", 2: "Visual peripheral", 3: "Somatomotor A", 4: "Somatomotor B",
    5: "Dorsal attention A", 6: "Dorsal attention B", 7: "Salience/VenAttn A",
    8: "Salience/VenAttn B", 9: "Limbic A", 10: "Limbic B", 11: "Control C",
    12: "Control A", 13: "Control B", 14: "Temporal parietal", 15: "Default C",
    16: "Default A", 17: "Default B",
}
# ONE outlined region, carrying one claim. Somatomotor B is where Yeo-17 puts auditory /
# peri-sylvian cortex -- the single place a voice-difference account of the human/robot
# effect predicts its largest value. Outlining three groups (visual, auditory, temporal
# parietal) was tried and cut: at figure size the dash patterns did not separate, and
# auditory and temporal parietal share a border, so labelling them by anatomy would have
# been ambiguous. Visual needs no outline -- it IS the dark cortex, and the text names it.
GROUPS = {"auditory": [4]}

# (key, contrast, eval_state, human-readable) -- read from network_contrasts.csv
PANELS = [
    ("condition_all", "cond_pooled", "all", "Condition effect (pooled model), all timepoints"),
    ("condition_comprehension", "cond_pooled", "comprehension", "Condition effect, comprehension"),
    ("condition_production", "cond_pooled", "production", "Condition effect, production"),
    ("deficit_all", "deficit_human", "all", "Cost of robot-training when predicting human"),
    ("deficit_robot_all", "deficit_robot", "all", "Cost of human-training when predicting robot"),
    # NeuroEngage's own version of the same contrast. Its two conditions share the SAME human
    # operator's voice, so speech is held constant by design and any effect must be visual --
    # which makes it the sharper test, despite being unpaired (disjoint cohorts) and so far
    # less sensitive than Marseille's n=25.
    ("ne_condition_all", "ne_cond_pooled", "all", "NeuroEngage condition effect, pooled model"),
]

# Per-network Shapley, read from network_shapley.csv. Column choices matter:
#   share  -- each channel's fraction of the accuracy the four channels explain in that
#             network. Ceiling-free, so this is the one that can carry a localisation claim.
#   delta  -- how much MORE the channel contributes for the human partner than the robot.
# Raw magnitude is deliberately NOT rendered: it is ceiling-confounded, and reading
# localisation off it is the mistake this whole section exists to avoid.
SHAPLEY_PANELS = [
    ("shapley_share_video", "Marseille", "video", "share_human",
     "Share of explained accuracy taken by the partner's appearance"),
    ("shapley_share_voice", "Marseille", "audio_operator", "share_human",
     "Share of explained accuracy taken by the partner's voice"),
    ("shapley_delta_video", "Marseille", "video", "delta_human_minus_robot",
     "Video channel: how much more it contributes for the human partner"),
    ("shapley_delta_voice", "Marseille", "audio_operator", "delta_human_minus_robot",
     "Partner's voice: how much more it contributes for the human partner"),
    # Same two channels in the corpus whose robot is silent and MORE visually variable. Rendered
    # on the same scale as Marseille's, so "NeuroEngage shows nothing" is something the reader
    # sees rather than something the caption asserts.
    ("shapley_delta_video_ne", "NeuroEngage", "video", "delta_human_minus_robot",
     "NeuroEngage, video channel: human minus robot"),
    ("shapley_delta_voice_ne", "NeuroEngage", "audio_operator", "delta_human_minus_robot",
     "NeuroEngage, partner's voice: human minus robot"),
    # The remaining two channels. The claim is that richness acts differently in each
    # channel, so rendering only the two that support it would beg the question -- and the
    # transcript is the one that runs BACKWARDS (robot > human: scripted speech is more
    # predictable from its own words), which the diverging ramp shows as rust against the
    # video panel's teal. The participant's own voice is the negative control and should
    # read as near-neutral; if it does not, the decomposition is not localising.
    ("shapley_delta_text", "Marseille", "text_without_tags", "delta_human_minus_robot",
     "Transcript: how much more it contributes for the human partner"),
    ("shapley_delta_own", "Marseille", "audio_participant", "delta_human_minus_robot",
     "Participant's own voice (control): human minus robot"),
    ("shapley_delta_text_ne", "NeuroEngage", "text_without_tags", "delta_human_minus_robot",
     "NeuroEngage, transcript: human minus robot"),
    ("shapley_delta_own_ne", "NeuroEngage", "audio_participant", "delta_human_minus_robot",
     "NeuroEngage, participant's own voice (control): human minus robot"),
]
# Panels that must share one colour scale. Rendering each of a pair to its own maximum makes a
# small effect look identical to a large one -- which would hide the asymmetry these two panels
# exist to show (0.44 vs 0.13 of ceiling). Anchored at zero, maximum taken over the group.
SCALE_GROUPS = {
    "deficit_all": "deficit", "deficit_robot_all": "deficit",
    "condition_all": "condition", "ne_condition_all": "condition",
    # All eight delta panels share one scale. The result being argued is that the four
    # channels differ in MAGNITUDE and in SIGN, so per-panel scaling would flatten exactly
    # the comparison the figure exists to make -- the transcript's reversal and the own-voice
    # control's near-zero would each be stretched to look like the video channel's effect.
    # Adding these four changes the shared range, so the four existing PNGs are re-rendered
    # and the copies in tribehri_2027/figures/ must be refreshed from outputs/figures/surfaces/.
    "shapley_delta_video": "delta", "shapley_delta_voice": "delta",
    "shapley_delta_video_ne": "delta", "shapley_delta_voice_ne": "delta",
    "shapley_delta_text": "delta", "shapley_delta_own": "delta",
    "shapley_delta_text_ne": "delta", "shapley_delta_own_ne": "delta",
}

# The outlined region carries a claim, so it belongs only on panels where that claim is at issue.
# Somatomotor B is at issue in the condition panels, where its pallor IS the result. On the two
# deficit panels the question is whether the cost is focal at all, and outlining one region there
# invites the reader to look for a locus the data do not support.
NO_OUTLINE = {"deficit_all", "deficit_robot_all"}

VIEWS = [("left", "lateral"), ("left", "medial"), ("right", "lateral"), ("right", "medial")]


def network_map(values: dict[int, float], networks: np.ndarray) -> np.ndarray:
    """Per-vertex array carrying each vertex's NETWORK-level value; medial wall -> NaN."""
    out = np.full(networks.shape, np.nan, dtype=np.float64)
    for net, value in values.items():
        out[networks == net] = value
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    networks = np.load(YEO)
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    table = pd.read_csv(ROOT / "outputs" / "yeo_contrasts" / "network_contrasts.csv")
    manifest = {}
    styles_ok = set(GROUPS)  # emptied per group if nilearn rejects linestyles

    # Resolve every panel's colour scale before rendering any of it, so members of a
    # SCALE_GROUP can be given the group's range rather than their own.
    scales = {}
    for key, contrast, state, _ in PANELS:
        rows = table[(table.contrast == contrast) & (table.eval_state == state)]
        if rows.empty:
            raise SystemExit(f"no rows for {contrast}/{state}")
        finite = rows.relative.to_numpy(dtype=float)
        scales[key] = (min(0.0, float(finite.min())), float(finite.max()))
    for group in set(SCALE_GROUPS.values()):
        members = [k for k, g in SCALE_GROUPS.items() if g == group and k in scales]
        if len(members) > 1:
            low = min(scales[k][0] for k in members)
            high = max(scales[k][1] for k in members)
            for k in members:
                scales[k] = (low, high)
            print(f"  scale group '{group}': {low:+.4f} to {high:+.4f} shared by "
                  f"{', '.join(members)}", flush=True)

    for key, contrast, state, label in PANELS:
        rows = table[(table.contrast == contrast) & (table.eval_state == state)]
        values = {int(r.network_id): float(r.relative) for r in rows.itertuples()}
        painted = network_map(values, networks)
        # Anchored at zero so "no effect" is the lightest step; shared across a group where one
        # is declared, so a smaller effect reads as smaller.
        vmin, vmax = scales[key]

        ranked = rows.sort_values("relative", ascending=False)
        manifest[key] = {
            "contrast": contrast, "eval_state": state, "label": label,
            "vmin": round(vmin, 4), "vmax": round(vmax, 4),
            "scale_group": SCALE_GROUPS.get(key),
            "diverging": bool(vmin < 0 < vmax),
            "own_max": round(float(rows.relative.max()), 4),
            "outlined": key not in NO_OUTLINE,
            # Unpaired arms record n as "26v19" (two disjoint cohorts), so keep it as text.
            "n_subjects": str(rows.n_subjects.iloc[0]),
            "paired": bool(int(rows.paired.iloc[0])),
            "n_sig": int((rows.p_holm < 0.05).sum()),
            "ranking": [{"network": r.network, "rel": round(float(r.relative), 4),
                         "q": float(r.p_holm), "base_r": round(float(r.baseline_r), 3)}
                        for r in ranked.itertuples()],
        }

        for hemi, view in VIEWS:
            offset = 0 if hemi == "left" else N_PER_HEMI
            hemi_map = painted[offset:offset + N_PER_HEMI]
            hemi_nets = networks[offset:offset + N_PER_HEMI].astype(float)
            figure = plt.figure(figsize=(4.2, 3.4))
            # bg_on_data=False keeps each parcel a FLAT, readable colour: the network value is
            # the only thing the fill encodes. Blending the sulcal map into the data (the
            # first attempt) produced a mottle that swamped a 0.03-0.16 range entirely.
            plotting.plot_surf(
                surf_mesh=fs[f"infl_{hemi}"], surf_map=hemi_map, bg_map=fs[f"sulc_{hemi}"],
                hemi=hemi, view=view, cmap=diverging(vmin, vmax), vmin=vmin, vmax=vmax,
                colorbar=False,
                bg_on_data=False, alpha=1.0, avg_method="median",
                figure=figure,
            )
            axes = figure.axes[0]
            for group, nets in ({} if key in NO_OUTLINE else GROUPS).items():
                mask = np.isin(hemi_nets, nets).astype(float)
                if mask.sum() < 5:
                    continue
                # nilearn forwards **kwargs down to the contour collection, but does not
                # document linestyles, so fall back to solid rather than lose the figure.
                # Identity does not depend on the dash: the HTML names each region by its
                # anatomy, and all three sit in unambiguous, non-adjacent territory.
                common = dict(surf_mesh=fs[f"infl_{hemi}"], roi_map=mask, levels=[1],
                              colors=[CONTOUR], axes=axes, figure=figure)
                try:
                    plotting.plot_surf_contours(**common, linewidths=2.0,
                                                linestyles=[DASH[group]])
                except TypeError:
                    styles_ok.discard(group)
                    plotting.plot_surf_contours(**common, linewidths=2.0)
            path = OUT / f"{key}_{hemi}_{view}.png"
            figure.savefig(path, dpi=170, transparent=True, bbox_inches="tight", pad_inches=0)
            plt.close(figure)
            # bbox_inches="tight" trims the FIGURE, not the empty space inside a 3-D axes,
            # which leaves the brain occupying about half the frame. Crop to the alpha
            # channel's own bounds so the layout is brain, not padding.
            from PIL import Image
            with Image.open(path) as image:
                image = image.convert("RGBA")
                box = image.getbbox()
                if box:
                    image.crop(box).save(path)
            print(f"  wrote {path.name}  {path.stat().st_size // 1024} KB")

    # Atlas key: the three outlined groups only, so the legend is 3 identities not 17.
    # ---- per-network Shapley panels ----
    shap = pd.read_csv(ROOT / "outputs" / "yeo_contrasts" / "network_shapley.csv")
    shapley_scales = {}
    for key, corpus, modality, column, _ in SHAPLEY_PANELS:
        rows = shap[(shap.corpus == corpus) & (shap.modality == modality)]
        if rows.empty:
            raise SystemExit(f"no shapley rows for {corpus}/{modality}")
        column_values = rows[column].to_numpy(dtype=float)
        shapley_scales[key] = (min(0.0, float(column_values.min())), float(column_values.max()))
    for group in set(SCALE_GROUPS.values()):
        members = [k for k, g in SCALE_GROUPS.items() if g == group and k in shapley_scales]
        if len(members) > 1:
            low = min(shapley_scales[k][0] for k in members)
            high = max(shapley_scales[k][1] for k in members)
            for k in members:
                shapley_scales[k] = (low, high)
            print(f"  shapley scale group '{group}': {low:+.4f} to {high:+.4f} shared by "
                  f"{', '.join(members)}", flush=True)

    for key, corpus, modality, column, label in SHAPLEY_PANELS:
        rows = shap[(shap.corpus == corpus) & (shap.modality == modality)]
        if rows.empty:
            raise SystemExit(f"no shapley rows for {corpus}/{modality}")
        values = {int(r.network_id): float(getattr(r, column)) for r in rows.itertuples()}
        painted = network_map(values, networks)
        vmin, vmax = shapley_scales[key]
        ranked = rows.sort_values(column, ascending=False)
        manifest[key] = {
            "corpus": corpus, "modality": modality, "column": column, "label": label,
            "vmin": round(vmin, 4), "vmax": round(vmax, 4),
            "scale_group": SCALE_GROUPS.get(key),
            "diverging": bool(vmin < 0 < vmax),
            "own_range": [round(float(rows[column].min()), 4), round(float(rows[column].max()), 4)],
            "spread_ratio": round(float(rows[column].max() / max(rows[column].min(), 1e-9)), 2),
            "ranking": [{"network": r.network, "value": round(float(getattr(r, column)), 4)}
                        for r in ranked.itertuples()],
        }
        for hemi, view in VIEWS:
            offset = 0 if hemi == "left" else N_PER_HEMI
            figure = plt.figure(figsize=(4.2, 3.4))
            plotting.plot_surf(
                surf_mesh=fs[f"infl_{hemi}"], surf_map=painted[offset:offset + N_PER_HEMI],
                bg_map=fs[f"sulc_{hemi}"], hemi=hemi, view=view, cmap=diverging(vmin, vmax),
                vmin=vmin, vmax=vmax,
                colorbar=False, bg_on_data=False, alpha=1.0, avg_method="median", figure=figure,
            )
            path = OUT / f"{key}_{hemi}_{view}.png"
            figure.savefig(path, dpi=170, transparent=True, bbox_inches="tight", pad_inches=0)
            plt.close(figure)
            from PIL import Image
            with Image.open(path) as image:
                image = image.convert("RGBA")
                box = image.getbbox()
                if box:
                    image.crop(box).save(path)
            print(f"  wrote {path.name}  {path.stat().st_size // 1024} KB")

    manifest["_render"] = {
        "contour_color": CONTOUR,
        "line_styles_applied": sorted(styles_ok),
        "groups": {k: [YEO17[n] for n in v] for k, v in GROUPS.items()},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nmanifest -> {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
