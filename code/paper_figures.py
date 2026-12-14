#!/usr/bin/env python
"""Main-text figures for tribehri_2027, plus the per-network appendix tables.

The paper carried eight tables and no figures.  Four of those tables were results that
are natively pictures -- a ratio per channel, the same 2x2 under two evaluation regimes,
a scatter of 25 participants, and a 17-network ranking -- so they are drawn here instead.

Nothing is recomputed.  Every value is read from the artifacts that produced the numbers
already in the draft, and the arm addressing is imported from `paper_stats.py` rather than
restated, so a figure cannot drift from the table it replaces:

  fig1_inputs      outputs/net_contrasts/inputs_{ratios,dose}.csv  (via inputs_summary.py)
  fig2_twobytwo    outputs/tables/{s2,transfer2}_subject_means.csv  (via paper_stats.ARMS)
  fig3_dose        outputs/dose_response/{per_subject,correlations}.csv  -- no longer called,
                   kept because the standalone scatter is still the clearest single view of
                   the appearance dose-response if one is needed
  fig4_anatomy     outputs/yeo_contrasts/{network_contrasts,network_shapley}.csv
  fig5_deficit_surface  figures/deficit_{all,robot_all}_*.png + surfaces/manifest.json

Each figure prints the values it plotted, so they can be checked against the draft by eye.
CPU only, offline.  Run it through Slurm:  sbatch code/paper_figures.sbatch
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm, to_rgb

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
PAPER = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/tribehri_2027")
FIGDIR = PAPER / "figures"
GENDIR = PAPER / "generated"

sys.path.insert(0, str(ROOT / "code"))
from paper_stats import ARMS, load, z  # noqa: E402  (same arm addressing as the stats)

COL = 3.33      # \columnwidth in acmart sigconf, inches
TEXT = 7.0      # \textwidth

# Greyscale-safe: one dark ink, one mid tone, one accent.  Matched arms are always the
# dark ink and mismatched the mid tone, in every panel of every figure.
INK = "#1a1a1a"
MID = "#8a8a8a"
ACCENT = "#0f5f8a"
LIGHT = "#c9c9c9"

CHANNELS = {
    "video": "partner's video",
    "audio_operator": "partner's voice",
    "audio_participant": "participant's voice",
    "text_without_tags": "conversation transcript",
}
# Ordered as the draft orders them: most reduced by the manipulation first.
CHANNEL_ORDER = ["video", "text_without_tags", "audio_operator", "audio_participant"]
# Camera-ready: data keys stay "Marseille"; the paper names the corpus after its authors.
DISPLAY = {}


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
    })


def save(fig, name: str) -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    out = FIGDIR / f"{name}.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


# --------------------------------------------------------------------------- fig 1

def fig1_inputs() -> None:
    """Section 5.2 in one float: what each partner supplied, and whether it predicted the cost.

    Replaces the old two-artifact arrangement (a ratio plot for the encoder's inputs, plus a
    dose-response scatter that was generated and never included). The two panels share their
    rows, so a measure's supply gap sits on the same line as its correlation with transfer
    cost and the pair can be read across in one movement -- which is the comparison the
    section is actually making, and the reason the raw-signal measures belong in the same
    float rather than in a paragraph of their own.
    """
    print("\n[fig1] inputs and dose-response")
    ratios = pd.read_csv(ROOT / "outputs" / "net_contrasts" / "inputs_ratios.csv")
    dose = pd.read_csv(ROOT / "outputs" / "net_contrasts" / "inputs_dose.csv")

    # (kind, label, group, measure). "head" rows are group captions, not data.
    LAYOUT = [
        ("head", "encoder inputs", None, None),
        ("row", "partner's video", "encoder inputs", "partner's video"),
        ("row", "partner's voice", "encoder inputs", "partner's voice"),
        ("row", "participant's voice", "encoder inputs", "participant's voice"),
        ("head", "partner video, raw signal", None, None),
        ("row", "optical flow", "partner video, raw signal", "optical flow"),
        ("row", "landmarks: total", "partner video, raw signal", "landmarks: total"),
        ("row", "landmarks: head", "partner video, raw signal", "landmarks: head"),
        ("row", "landmarks: expression", "partner video, raw signal", "landmarks: expression"),
        ("head", "partner voice, raw signal", None, None),
        ("row", "F0 spread", "partner voice, raw signal", "F0 spread"),
        ("row", "spectral flux", "partner voice, raw signal", "spectral flux"),
    ]
    positions = {index: len(LAYOUT) - 1 - index for index in range(len(LAYOUT))}

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(COL, 2.75), sharey=True,
        gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.12})

    def lookup(group: str, measure: str, corpus: str, variant: str):
        hit = ratios[(ratios["group"] == group) & (ratios["measure"] == measure)
                     & (ratios["corpus"] == corpus) & (ratios["variant"] == variant)]
        return float(hit["ratio"].iloc[0]) if len(hit) else None

    for index, (kind, label, group, measure) in enumerate(LAYOUT):
        y = positions[index]
        if kind == "head":
            left.text(-0.02, y, label, transform=left.get_yaxis_transform(),
                      ha="right", va="center", fontsize=6, style="italic", color=MID)
            continue
        variance_variant = "variance" if group == "encoder inputs" else "raw"
        for corpus, colour, marker, offset in (("Marseille", INK, "o", 0.20),
                                               ("NeuroEngage", ACCENT, "s", -0.20)):
            value = lookup(group, measure, corpus, variance_variant)
            if value is None:
                continue
            left.plot([1, value], [y + offset] * 2, color=LIGHT, lw=2.0,
                      solid_capstyle="butt", zorder=1)
            left.scatter([value], [y + offset], s=17, color=colour, marker=marker, zorder=4,
                         label=DISPLAY.get(corpus, corpus) if index == 1 else None)
            print(f"  {corpus:12s} {measure:22s} ratio {value:5.2f}")

        hit = dose[(dose["group"] == group) & (dose["measure"] == measure)]
        if hit.empty:
            continue
        hit = hit.iloc[0]
        # Emphasis needs BOTH the interval and the test. The percentile bootstrap is
        # anti-conservative at n=25 and puts `landmarks: expression` at [+0.006, +0.619] while
        # its p is .106; marking that solid would claim a result the paper does not make, and
        # dropping the CI in favour of p would stop showing the uncertainty that is the point
        # of the panel.
        resolves = (hit["ci95_low"] > 0 or hit["ci95_high"] < 0) and hit["p"] < 0.05
        right.plot([hit["ci95_low"], hit["ci95_high"]], [y] * 2,
                   color=INK if resolves else MID, lw=1.0, solid_capstyle="round", zorder=2)
        right.scatter([hit["r"]], [y], s=17, zorder=3,
                      color=INK if resolves else "white",
                      edgecolor=INK if resolves else MID, lw=0.7)
        print(f"               {measure:22s} r {hit['r']:+.3f} "
              f"[{hit['ci95_low']:+.3f}, {hit['ci95_high']:+.3f}]  p {hit['p']:.3f}")

    left.axvline(1.0, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=2)
    left.set_xscale("log")
    left.set_xlim(0.68, 3.2)
    left.set_xticks([0.7, 1, 2, 3])
    left.set_xticklabels(["0.7", "1", "2", "3"])
    left.set_xlabel("human $/$ robot partner")
    left.set_ylim(-0.7, len(LAYOUT) - 0.3)
    left.set_yticks([positions[i] for i, r in enumerate(LAYOUT) if r[0] == "row"])
    left.set_yticklabels([r[1] for r in LAYOUT if r[0] == "row"])
    left.tick_params(axis="y", length=0)

    right.axvline(0.0, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    right.set_xlim(-0.6, 0.88)
    right.set_xticks([-0.5, 0, 0.5])
    right.set_xlabel("$r$ with transfer cost")
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", length=0)

    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               handletextpad=0.2, columnspacing=1.4, bbox_to_anchor=(0.55, -0.08))
    save(fig, "fig1_inputs")


# --------------------------------------------------------------------------- fig 2

# (panel title, regime label, {test column: (matched arm, mismatched arm)})
PANELS = [
    ("Marseille", "held-out runs, $n=25$", {
        "predicting human": ("mar_h2h", "mar_r2h"),
        "predicting robot": ("mar_r2r", "mar_h2r"),
    }),
    ("Marseille", "held-out participants, 5 seeds", {
        "predicting human": ("mar_loso_h2h", "mar_loso_r2h"),
        "predicting robot": ("mar_loso_r2r", "mar_loso_h2r"),
    }),
    ("NeuroEngage", "held-out participants", {
        "predicting human": ("ne_loso_h2h", "ne_loso_r2h"),
        "predicting robot": ("ne_loso_r2r", "ne_loso_h2r"),
    }),
]


def fig2_twobytwo() -> None:
    """Matched vs mismatched training, per participant (replaces tab:within + tab:transfer)."""
    print("\n[fig2] matched vs mismatched training")
    fig, axes = plt.subplots(1, 3, figsize=(TEXT, 2.25))
    fig.subplots_adjust(wspace=0.28)

    for letter, (ax, (corpus, regime, columns)) in zip("abc", zip(axes, PANELS)):
        offsets, annotations, extremes = {}, [], []
        for block, (label, (matched, mismatched)) in enumerate(columns.items()):
            left = load(*ARMS[matched])
            right = load(*ARMS[mismatched])
            shared = sorted(set(left.index) & set(right.index))
            lz, rz = z(left.loc[shared].to_numpy()), z(right.loc[shared].to_numpy())
            x0, x1 = block * 1.6, block * 1.6 + 0.7
            offsets[label] = (x0 + x1) / 2

            # Reported on the correlation scale, as everything else in the paper is: the
            # mean over participants of tanh(z_s), with the SEM of that mean.  Fisher-z is
            # used for the pairing and the sign, never for the plotted level.
            lr, rr = np.tanh(lz), np.tanh(rz)
            for a, b in zip(lr, rr):
                ax.plot([x0, x1], [a, b], color=LIGHT, lw=0.45, zorder=1,
                        solid_capstyle="round")
            for x, values, colour in ((x0, lr, INK), (x1, rr, MID)):
                sem = values.std(ddof=1) / np.sqrt(len(values))
                ax.errorbar([x], [values.mean()], yerr=[sem], color=colour, marker="o",
                            ms=4.5, lw=1.2, capsize=2.2, zorder=3)
            ax.plot([x0, x1], [lr.mean(), rr.mean()], color=INK, lw=1.3, zorder=2)

            differences = lz - rz
            rel = (lr.mean() - rr.mean()) / abs(lr.mean())
            ahead = int((differences > 0).sum())
            print(f"  {corpus:12s} {regime:24s} {label:18s} "
                  f"matched {lr.mean():.4f}+-{lr.std(ddof=1) / np.sqrt(len(lr)):.4f}  "
                  f"mismatched {rr.mean():.4f}+-{rr.std(ddof=1) / np.sqrt(len(rr)):.4f}  "
                  f"rel {-100 * rel:+.1f}%  ahead {ahead}/{len(shared)}")
            annotations.append(((x0 + x1) / 2,
                                f"$-{100 * rel:.1f}\\%$" if rel > 0 else f"$+{-100 * rel:.1f}\\%$",
                                f"{ahead}/{len(shared)}"))
            extremes += [lr.min(), rr.min(), lr.max(), rr.max()]

        # Headroom first, then the annotations at one shared height, so they cannot
        # collide with a participant's line or with the panel title.
        low, high = min(extremes), max(extremes)
        span = high - low
        ax.set_ylim(low - 0.06 * span, high + 0.30 * span)
        for x, drop, ahead_label in annotations:
            ax.text(x, high + 0.20 * span, drop, ha="center", va="center",
                    fontsize=7, color=INK)
            ax.text(x, high + 0.08 * span, ahead_label, ha="center", va="center",
                    fontsize=6, color=MID)

        ax.set_xticks(sorted(offsets.values()))
        ax.set_xticklabels([label.replace("predicting ", "") for label in columns])
        ax.set_xlim(-0.45, 2.75)
        ax.set_title(f"({letter}) {corpus}\n{regime}", pad=4, fontsize=7, fontweight="bold")
        ax.tick_params(axis="x", length=0)

    axes[0].set_ylabel("accuracy $\\tanh \\hat z_s$")
    axes[1].set_xlabel("test partner")
    handles = [plt.Line2D([], [], color=INK, marker="o", ms=4.5, lw=1.2),
               plt.Line2D([], [], color=MID, marker="o", ms=4.5, lw=1.2),
               plt.Line2D([], [], color=LIGHT, lw=0.8)]
    fig.legend(handles, ["matched training", "mismatched training", "one participant"],
               loc="lower center", ncol=3, frameon=False, handletextpad=0.4,
               columnspacing=1.6, bbox_to_anchor=(0.5, -0.16))
    save(fig, "fig2_twobytwo")


# --------------------------------------------------------------------------- fig 3

def fig3_dose() -> None:
    """Transfer cost against the partner-video gap, 25 participants (new float)."""
    print("\n[fig3] dose-response")
    points = pd.read_csv(ROOT / "outputs" / "dose_response" / "per_subject.csv")
    corr = pd.read_csv(ROOT / "outputs" / "dose_response" / "correlations.csv")
    video = points[points["modality"] == "video"]
    row = corr[(corr["predictor"] == "log_ratio") & (corr["modality"] == "video")
               & (corr["outcome"] == "transfer_cost") & (~corr["adjusted"])].iloc[0]

    fig, ax = plt.subplots(figsize=(COL, 1.85))
    x = video["log_ratio"].to_numpy()
    y = video["transfer_cost"].to_numpy()
    ax.scatter(x, y, s=18, facecolor="white", edgecolor=INK, lw=0.8, zorder=3)
    slope, intercept = np.polyfit(x, y, 1)
    grid = np.linspace(x.min(), x.max(), 100)
    ax.plot(grid, slope * grid + intercept, color=ACCENT, lw=1.3, zorder=2)
    ax.axhline(0, color=MID, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.set_ylim(min(y.min(), 0) - 0.02 * np.ptp(y), y.max() + 0.22 * np.ptp(y))
    ax.set_xlabel("partner-video gap (log variance ratio, human $/$ robot)")
    ax.set_ylabel("transfer cost\n($\\Delta \\hat z$, human runs)")
    ax.text(0.03, 0.95, f"$r = {row['pearson_r']:+.3f}$, $p = {row['p']:.3f}$, $n = 25$",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
    print(f"  r {row['pearson_r']:+.3f}  p {row['p']:.3f}  rho {row['spearman_rho']:+.3f}  "
          f"n {len(x)}")
    save(fig, "fig3_dose")


# --------------------------------------------------------------------------- fig 4

CONDITION = [("cond_pooled", "condition effect", INK, "o")]
# The mistraining costs no longer share this figure -- they are rendered on the surface, see
# fig5_deficit_surface.  Keeping them here forced three different denominators onto one row and
# put two oppositely-signed contrasts side by side: `deficit_human` is human-trained minus
# robot-trained, `deficit_robot` is robot-trained minus human-trained.  Both plot as positive
# costs, which reads as one quantity measured twice and is not.
COSTS = [("deficit_human", "cost predicting human", ACCENT, "s"),
         ("deficit_robot", "cost predicting robot", MID, "^")]
FOREST = CONDITION + COSTS

# Rows whose *absence* from the condition effect is itself the evidence: the auditory and
# peri-sylvian networks, where the informational account would have predicted the effect if it
# ran through speech.  (These are NOT the two highest baselines in the atlas -- Visual
# peripheral outranks Temporal parietal on every reference arm -- so the shading is an
# anatomical selection, not a ceiling-artefact control.)
HIGHLIGHT = ("Somatomotor B", "Temporal parietal")


def pale(colour: str, amount: float = 0.6) -> tuple:
    """Blend toward white.  A non-significant marker must not read as strongly as the rest;
    drawing it hollow but in full saturation, as this figure used to, does not achieve that."""
    rgb = np.array(to_rgb(colour))
    return tuple(rgb + (1.0 - rgb) * amount)


def forest(ax, frame, order, ypos, series, mean_line: bool, column: str = "relative") -> None:
    """One ceiling-normalised contrast per marker, with a precision whisker.

    Significance (filled marker) is the sign-flip permutation, Holm-corrected across the 17
    networks.  The whisker is +-1.96 SEM over participants on the same normalised scale, a
    normal approximation drawn for precision -- it is not the test, and the two can disagree.

    `column` picks the normalisation: "relative" divides by the reference arm, "relative_sym"
    by the mean of the two arms.  The whisker follows it, or the interval and the point would
    be on different scales.
    """
    baseline = "baseline_z" if column == "relative" else "baseline_sym_z"
    for contrast, label, colour, marker in series:
        sub = frame[frame["contrast"] == contrast].set_index("network")
        for name in order:
            row = sub.loc[name]
            half = 1.96 * row["sem_dz"] / abs(row[baseline])
            significant = row["p_holm"] < 0.05
            ax.plot([row[column] - half, row[column] + half], [ypos[name]] * 2,
                    color=colour if significant else pale(colour),
                    lw=0.8, solid_capstyle="butt", zorder=2)
            ax.scatter([row[column]], [ypos[name]], s=20, marker=marker,
                       color=colour if significant else "white",
                       edgecolor=colour if significant else pale(colour, 0.5),
                       lw=0.9, zorder=3, label=label if name == order[0] else None)
        if mean_line:
            # The claim about these two series is that they are flat, not that they rank;
            # a mean line is what makes flatness visible where scatter reads as noise.
            ax.axvline(sub[column].mean(), color=colour, lw=0.6, ls=":", zorder=1)
        print(f"  {label:24s} {int((sub['p_holm'] < 0.05).sum())}/17 networks, "
              f"rel {sub[column].min():+.3f} to {sub[column].max():+.3f}, "
              f"mean {sub[column].mean():+.3f}")
    ax.axvline(0, color=INK, lw=0.6, zorder=1)


def fig4_anatomy() -> None:
    """Where the condition effect lands, and which channel carries it.

    Three panels, all from the SAME pooled model and the same reference: the ceiling in (a) is
    literally the denominator of (b), and (c) attributes (b).  The mistraining costs used to sit
    between (b) and (c); they are on the surface now (fig5_deficit_surface), because carrying
    them here meant three different denominators on one row and two oppositely-signed contrasts
    drawn as if they were one quantity measured twice.

    Normalisation is `relative_sym` -- mean_dz over the MEAN of the two arms.  `cond_pooled` is
    one model scored on two test sets, so neither is a reference; dividing by the robot cell,
    as this figure used to, both inflated the effect (by 4-8%) and made it depend on which test
    set was named second.
    """
    print("\n[fig4] network anatomy")
    contrasts = pd.read_csv(ROOT / "outputs" / "yeo_contrasts" / "network_contrasts.csv")
    contrasts = contrasts[contrasts["eval_state"] == "all"]
    shapley = pd.read_csv(ROOT / "outputs" / "yeo_contrasts" / "network_shapley.csv")
    shapley = shapley[shapley["corpus"] == "Marseille"]

    order = (contrasts[contrasts["contrast"] == "cond_pooled"]
             .sort_values("relative_sym", ascending=True)["network"].tolist())
    ypos = {name: i for i, name in enumerate(order)}

    fig, axes = plt.subplots(
        1, 3, figsize=(TEXT, 3.2), sharey=True,
        gridspec_kw={"width_ratios": [0.60, 1.00, 1.26], "wspace": 0.09})

    for ax in axes[:2]:
        for name in HIGHLIGHT:
            ax.axhspan(ypos[name] - 0.5, ypos[name] + 0.5, color="#ededed", lw=0, zorder=0)

    # (a) how predictable each network is at all -- the pooled model averaged over BOTH test
    # sets, so the bar is partner-neutral and is exactly what (b) divides by.
    base = (contrasts[contrasts["contrast"] == "cond_pooled"]
            .set_index("network")["baseline_sym_z"])
    axes[0].barh([ypos[n] for n in order], [base[n] for n in order],
                 color=LIGHT, edgecolor=INK, lw=0.4, height=0.62, zorder=2)
    axes[0].set_xlabel("baseline $\\bar z$")
    axes[0].set_title("(a) predictability", pad=3, loc="left", fontsize=6.5)

    # (b) test set varies, training fixed: what distinguishes the two partners
    forest(axes[1], contrasts, order, ypos, CONDITION, mean_line=False, column="relative_sym")
    axes[1].set_xlabel("ceiling-normalised effect")
    axes[1].set_title("(b) partner\ndifference", pad=3, loc="left", fontsize=6.5)

    # (c) the condition effect of panel (b) attributed to the four channels
    matrix = np.zeros((len(order), len(CHANNEL_ORDER)))
    stars = np.zeros_like(matrix, dtype=bool)
    for col, modality in enumerate(CHANNEL_ORDER):
        sub = shapley[shapley["modality"] == modality].set_index("network")
        for name in order:
            matrix[ypos[name], col] = sub.loc[name, "delta_human_minus_robot"]
            stars[ypos[name], col] = sub.loc[name, "p_holm_delta"] < 0.05
        print(f"  shapley {CHANNELS[modality]:24s} {int(stars[:, col].sum())}/17 networks, "
              f"delta {sub['delta_human_minus_robot'].min():+.4f} to "
              f"{sub['delta_human_minus_robot'].max():+.4f}")

    limit = float(np.abs(matrix).max())
    image = axes[2].imshow(matrix, aspect="auto", cmap="RdBu_r", origin="lower",
                           norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
                           extent=(-0.5, len(CHANNEL_ORDER) - 0.5, -0.5, len(order) - 0.5))
    for (row_index, col_index), flag in np.ndenumerate(stars):
        if flag:
            # Dark cells need a light marker, or the asterisk disappears into them.
            dark = abs(matrix[row_index, col_index]) > 0.6 * limit
            axes[2].text(col_index, row_index, "*", ha="center", va="center",
                         fontsize=8, color="white" if dark else "black")
    axes[2].set_xticks(range(len(CHANNEL_ORDER)))
    # The full channel names do not fit this column pitch at a readable size, and rotating
    # them runs the long ones under panel (b); they are abbreviated here and glossed in the
    # caption.  "partner" vs "own" is the distinction that has to survive, so it is kept.
    axes[2].set_xticklabels(["partner\nvideo", "transcript",
                             "partner\nvoice", "own\nvoice"], fontsize=6)
    axes[2].tick_params(axis="x", length=0, pad=2)
    axes[2].set_title("(c) channel carrying (b)", pad=3, loc="left", fontsize=6.5)
    bar = fig.colorbar(image, ax=axes[2], fraction=0.05, pad=0.02)
    bar.set_label("$\\phi$ human $-$ robot", fontsize=6.5)
    bar.ax.tick_params(labelsize=6)

    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order)
    for label in axes[0].get_yticklabels():
        if label.get_text() in HIGHLIGHT:
            label.set_fontweight("bold")
    axes[0].set_ylim(-0.6, len(order) - 0.4)

    # No legend: (b) now carries a single series, and (c) has its own colourbar.
    save(fig, "fig4_anatomy")


# --------------------------------------------------------------------------- fig 5

# The two mistraining costs, on the surface.  They used to be panel (c) of fig4; a forest of
# two oppositely-signed series with two more denominators was the wrong instrument for a
# result whose content is "everywhere, and far larger on one side than the other".
DEFICIT_PANELS = [
    ("deficit_all", "(a) cost of robot-training, predicting human"),
    ("deficit_robot_all", "(b) cost of human-training, predicting robot"),
]
SURFACE_VIEWS = [("left", "lateral"), ("left", "medial"),
                 ("right", "lateral"), ("right", "medial")]


def fig5_deficit_surface() -> None:
    """The cost of robot-training when predicting human conversation, on the surface.

    One contrast, four views in a 2x2 at column width.  The reverse direction (`deficit_robot`)
    is deliberately not drawn: at a fifth the magnitude it reads as an empty brain next to a
    full one, which overstates a difference the text already gives as numbers, and it cost the
    figure the size at which a single hemisphere is legible.

    Nothing is re-rendered.  The PNGs come from `render_yeo_surfaces.py` and are painted on the
    zero-anchored scale shared by both deficit panels (SCALE_GROUPS "deficit"), so this one is
    NOT stretched to its own maximum -- the colourbar's top is the pair's maximum, which is
    this panel's, and the reverse direction would occupy only its lowest fifth.
    """
    import json
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    import matplotlib.image as mpimg

    print("\n[fig5] mistraining cost on the surface")
    manifest = json.loads((ROOT / "outputs" / "figures" / "surfaces"
                           / "manifest.json").read_text())
    key = "deficit_all"
    entry = manifest[key]
    vmin = min(manifest[k]["vmin"] for k, _ in DEFICIT_PANELS)
    vmax = max(manifest[k]["vmax"] for k, _ in DEFICIT_PANELS)

    # The bar must be the map's own ramp, so it is imported rather than restated -- a
    # hand-copied ramp silently drifts from the PNGs it labels.
    sys.path.insert(0, str(ROOT / "code"))
    from render_yeo_surfaces import SEQ as seq  # noqa: E402

    fig, axes = plt.subplots(2, 2, figsize=(COL, COL),
                             gridspec_kw={"wspace": 0.0, "hspace": 0.0})
    for ax, (hemi, view) in zip(axes.ravel(), SURFACE_VIEWS):
        ax.imshow(mpimg.imread(FIGDIR / f"{key}_{hemi}_{view}.png"))
        ax.set_axis_off()

    # Horizontal, under the grid: a vertical bar beside a square block eats the width the
    # 2x2 exists to spend on the surfaces.
    bar = fig.colorbar(ScalarMappable(norm=Normalize(vmin, vmax), cmap=seq),
                       ax=axes, orientation="horizontal",
                       fraction=0.045, pad=0.015, aspect=32)
    bar.set_label("cost as a fraction of the network's ceiling", fontsize=6.5)
    bar.ax.tick_params(labelsize=6)
    print(f"  {key:18s} own max {entry['own_max']:.4f}  "
          f"{entry['n_sig']}/17 significant  n={entry['n_subjects']}  "
          f"scale {vmin:.3f}..{vmax:.3f}")
    save(fig, "fig5_deficit_surface")


# --------------------------------------------------------- appendix: per-network tables

def appendix_tables() -> None:
    """The numbers behind fig4, demoted from the main text but not dropped."""
    print("\n[appendix] per-network tables")
    GENDIR.mkdir(parents=True, exist_ok=True)
    contrasts = pd.read_csv(ROOT / "outputs" / "yeo_contrasts" / "network_contrasts.csv")
    contrasts = contrasts[contrasts["eval_state"] == "all"]
    shapley = pd.read_csv(ROOT / "outputs" / "yeo_contrasts" / "network_shapley.csv")
    shapley = shapley[shapley["corpus"] == "Marseille"]
    order = (contrasts[contrasts["contrast"] == "cond_pooled"]
             .sort_values("relative_sym", ascending=False)["network"].tolist())

    lines = ["% Generated by TribeHRI/code/paper_figures.py -- do not edit by hand.",
             "\\begin{table*}[t]", "\\centering", "\\small",
             "\\caption{Every network behind Figure~\\ref{fig:anatomy}, "
             "Marseille, held-out runs, $n = 25$, ordered by "
             "the condition effect. $q$ is Holm-corrected across the 17 networks within a "
             "contrast. The condition effect is normalised by the mean of the two test sets, "
             "which is the $\\bar z$ column, since neither is a reference; the two costs are "
             "normalised by their own mismatched arm, per Equation~\\ref{eq:rel}, so their "
             "denominators differ from the $\\bar z$ shown and from each other.}",
             "\\label{tab:networks-full}",
             "\\begin{tabular}{lccccccc}", "\\toprule",
             " & & \\multicolumn{2}{c}{condition effect} & "
             "\\multicolumn{2}{c}{cost predicting human} & "
             "\\multicolumn{2}{c}{cost predicting robot} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
             "network & $\\bar z$ & rel & $q$ & rel & $q$ & rel & $q$ \\\\", "\\midrule"]
    for name in order:
        cells = []
        base = None
        for contrast, _, _, _ in FOREST:
            row = contrasts[(contrasts["contrast"] == contrast)
                            & (contrasts["network"] == name)].iloc[0]
            # cond_pooled is one model on two test sets, so it takes the symmetric
            # denominator the figure uses; the deficits have a genuine reference arm.
            column = "relative_sym" if contrast == "cond_pooled" else "relative"
            base = row["baseline_sym_z"] if base is None else base
            cells.append(f"${row[column]:+.3f}$ & ${row['p_holm']:.3f}$")
        lines.append(f"{name} & ${base:.3f}$ & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]

    lines += ["\\begin{table*}[t]", "\\centering", "\\small",
              "\\caption{Shapley attribution of the condition effect to the four input "
              "channels, every network, Marseille, held-out runs, $n = 25$ paired. Human "
              "minus robot; $q$ is Holm-corrected within each channel across the 17 "
              "networks.}",
              "\\label{tab:shapley-full}",
              "\\begin{tabular}{lcccccccc}", "\\toprule",
              " & \\multicolumn{2}{c}{partner's video} & "
              "\\multicolumn{2}{c}{conversation transcript} & "
              "\\multicolumn{2}{c}{partner's voice} & "
              "\\multicolumn{2}{c}{participant's voice} \\\\",
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
              "network & $\\Delta\\phi$ & $q$ & $\\Delta\\phi$ & $q$ & $\\Delta\\phi$ & $q$ "
              "& $\\Delta\\phi$ & $q$ \\\\", "\\midrule"]
    for name in order:
        cells = []
        for modality in CHANNEL_ORDER:
            row = shapley[(shapley["modality"] == modality)
                          & (shapley["network"] == name)].iloc[0]
            cells.append(f"${row['delta_human_minus_robot']:+.4f}$ & "
                         f"${row['p_holm_delta']:.3f}$")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]

    out = GENDIR / "network_tables.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {out} ({len(order)} networks x 2 tables)")


def main() -> None:
    style()
    fig1_inputs()
    fig2_twobytwo()
    # fig3_dose is folded into fig1's right-hand panel: Section 5.2 now carries one float,
    # and the standalone scatter was generated but never included in the draft.
    fig4_anatomy()
    # fig5_deficit_surface(): not in the camera-ready (the costs are in tab:networks-full)
    appendix_tables()
    print("\ndone")


if __name__ == "__main__":
    main()
