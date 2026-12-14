"""Does the MEASURED auditory response differ between a human and a synthetic partner?

Motivating problem. The paper's condition result is an *encoding accuracy* comparison, and
accuracy is blind to a class of difference that matters here. Each model is scored on runs whose
audio it is also given, so if a text-to-speech partner drives a **different but equally
predictable** auditory response, accuracy is unchanged. Marseille's robot speech is scripted
synthetic playback and the manipulation is enormous in the inputs -- the operator-audio embeddings
decode the condition at 0.993 against a 0.502 baseline (`outputs/separability/`) -- so "the
condition difference is visual" cannot rest on accuracy alone, and "the two conditions produce
nearly the same cortical response" is not licensed by an accuracy map at all.

This script tests the response directly, two ways, on the measured BOLD:

1. AMPLITUDE. Per subject and condition, the comprehension-minus-silence contrast map (partner
   speaking vs nobody speaking), averaged over that condition's runs, then compared between
   conditions -- paired across the 25 participants, per Yeo network, Holm over 17, with a TOST so
   a null is interpretable. Production-minus-silence is the companion: the participant's own
   speech is the channel that does *not* differ between conditions (own voice decodes at chance),
   so a partner effect there would indicate something other than the partner's voice.

2. PATTERN. Split-half reliability of the contrast map *within* a condition against the
   correlation *between* conditions. Reliability is the ceiling: if between-condition similarity
   sits at the within-condition ceiling the response pattern is the same, and if it sits below,
   it is not. This is the comparison an accuracy difference cannot make, because it never leaves
   the measured data.

Per-run z-scoring removes each vertex's run mean, so only *within-run* contrasts are meaningful
here -- which is what both measures use. State labels come from the same 2 Hz speaker files and
the same decoder the model's own state-resolved evaluation uses, at the same alignment.

CPU only, nothing retrained. Also re-tests the network-level accuracy nulls with a TOST, since
"nothing in auditory cortex" was never equivalence-tested.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr")
CLEAN = ROOT / "datasets_clean"
MAPS = ROOT / "TribeHRI" / "outputs" / "deficit_maps"
YEO = ROOT / "brainai/paper_pipeline/outputs/11_build_yeo17_mapping/yeo17_fsaverage5.npy"
OUT = Path("outputs/response_contrast")

sys.path.insert(0, str(ROOT / "dialog2brain" / "tribev2"))
from dialog2brain.data import adaptive_pool_rows, read_parquet_matrix, speaker_state_ids  # noqa: E402

STATE = {"none": 0, "production": 1, "comprehension": 2, "overlap": 3}
YEO17 = {
    1: "Visual central", 2: "Visual peripheral", 3: "Somatomotor A", 4: "Somatomotor B",
    5: "Dorsal attention A", 6: "Dorsal attention B", 7: "Salience/VenAttn A",
    8: "Salience/VenAttn B", 9: "Limbic A", 10: "Limbic B", 11: "Control C",
    12: "Control A", 13: "Control B", 14: "Temporal parietal", 15: "Default C",
    16: "Default A", 17: "Default B",
}
AUDITORY = 4          # Yeo-17 puts auditory / peri-sylvian cortex in Somatomotor B
MARGIN = 0.02         # the paper's equivalence margin, in the units of each measure
CONDITIONS = {"human": "marseille_human", "robot": "marseille_robot"}
MEASURES = ("comprehension", "comprehension_gap2", "comprehension_gap3",
            "comprehension_vs_production", "production", "production_gap2", "production_gap3")


def holm(pvalues: np.ndarray) -> np.ndarray:
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    running, m = 0.0, len(pvalues)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def clean_silence(states: np.ndarray, gap: int) -> np.ndarray:
    """Silence TRs at least `gap` TRs away from any speech.

    The uncontrolled version of this test is confounded: the two conditions differ 2x in how much
    silence they contain (9.1 vs 18.9 TRs per run) because the scripted partner speaks less and is
    never interrupted, so the human condition's silence is short inter-turn gaps that the
    haemodynamic response has not returned to baseline in, while the robot's is genuine pause.
    That alone would inflate a comprehension-minus-silence contrast for the robot, which is the
    direction the uncontrolled test reports. Requiring distance from speech makes the two
    baselines comparable, at the cost of discarding most of the human condition's silence.
    """
    speech = states != STATE["none"]
    if gap <= 0:
        return ~speech
    distance = np.full(len(states), len(states), dtype=int)
    indices = np.flatnonzero(speech)
    if len(indices) == 0:
        return ~speech
    for position in range(len(states)):
        distance[position] = np.min(np.abs(indices - position))
    return (~speech) & (distance >= gap)


def run_contrasts(brain: np.ndarray, states: np.ndarray) -> dict[str, np.ndarray | None]:
    """Per-run contrast maps. Several baselines, because the obvious one is confounded."""
    out: dict[str, np.ndarray | None] = {}

    def contrast(active: np.ndarray, baseline: np.ndarray) -> np.ndarray | None:
        if active.sum() < 3 or baseline.sum() < 3:
            return None
        return brain[active].mean(axis=0) - brain[baseline].mean(axis=0)

    comprehension = states == STATE["comprehension"]
    production = states == STATE["production"]
    for name, active in (("comprehension", comprehension), ("production", production)):
        out[name] = contrast(active, states == STATE["none"])           # uncontrolled
        for gap in (2, 3):
            out[f"{name}_gap{gap}"] = contrast(active, clean_silence(states, gap))
    # The best-controlled comparison: both states are speech and both are abundant in both
    # conditions, so baseline contamination is symmetric and no silence estimate is needed.
    out["comprehension_vs_production"] = contrast(comprehension, production)
    return out


def collect() -> tuple[dict, dict]:
    """{(subject, condition, measure): [per-run maps]} and per-run TR counts."""
    maps: dict[tuple[str, str, str], list[np.ndarray]] = {}
    counts = []
    for condition, tree in CONDITIONS.items():
        for brain_path in sorted((CLEAN / tree).glob("sub-*/brain/*_brain.parquet")):
            subject = brain_path.parts[-3]
            state_path = (brain_path.parent.parent / "speaker_state" /
                          brain_path.name.replace("_brain.parquet", "_speaker_state.parquet"))
            if not state_path.exists():
                print(f"  missing states for {brain_path.name}", flush=True)
                continue
            brain = read_parquet_matrix(brain_path)
            states = speaker_state_ids(adaptive_pool_rows(read_parquet_matrix(state_path),
                                                          brain.shape[0]))
            counts.append({"condition": condition, "subject": subject, "run": brain_path.stem,
                           "n_tr": brain.shape[0],
                           **{name: int((states == index).sum()) for name, index in STATE.items()}})
            for measure, value in run_contrasts(brain, states).items():
                if value is not None:
                    maps.setdefault((subject, condition, measure), []).append(value)
        print(f"  {condition}: {sum(1 for k in maps if k[1] == condition)} subject-measure cells",
              flush=True)
    return maps, pd.DataFrame(counts)


def network_means(vertex_map: np.ndarray, networks: np.ndarray) -> np.ndarray:
    return np.array([np.nanmean(vertex_map[networks == net]) for net in range(1, 18)])


def tost(differences: np.ndarray, margin: float) -> float:
    n = len(differences)
    se = differences.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0
    return float(max(stats.t.sf((differences.mean() + margin) / se, n - 1),
                     stats.t.cdf((differences.mean() - margin) / se, n - 1)))


def amplitude_test(maps: dict, networks: np.ndarray) -> pd.DataFrame:
    rows = []
    for measure in MEASURES:
        subjects = sorted({k[0] for k in maps if k[2] == measure
                           and (k[0], "human", measure) in maps
                           and (k[0], "robot", measure) in maps})
        if len(subjects) < 5:
            print(f"  {measure}: only {len(subjects)} subjects with both conditions -- skipped",
                  flush=True)
            continue
        per_condition = {}
        for condition in CONDITIONS:
            per_condition[condition] = np.stack([
                network_means(np.mean(maps[(s, condition, measure)], axis=0), networks)
                for s in subjects
            ])                                                    # subjects x 17
        difference = per_condition["human"] - per_condition["robot"]
        t = stats.ttest_1samp(difference, 0.0, axis=0)
        q = holm(np.atleast_1d(t.pvalue))
        for index in range(17):
            values = difference[:, index]
            rows.append({
                "measure": measure, "network_id": index + 1, "network": YEO17[index + 1],
                "n_subjects": len(subjects),
                "human": float(per_condition["human"][:, index].mean()),
                "robot": float(per_condition["robot"][:, index].mean()),
                "delta": float(values.mean()),
                "sem": float(values.std(ddof=1) / np.sqrt(len(values))),
                "d_z": float(values.mean() / values.std(ddof=1)),
                "p": float(np.atleast_1d(t.pvalue)[index]), "p_holm": float(q[index]),
                "p_tost": tost(values, MARGIN),
                "min_equivalence_margin": float(
                    abs(values.mean()) + stats.t.ppf(0.95, len(values) - 1)
                    * values.std(ddof=1) / np.sqrt(len(values))),
                "subjects_human_higher": int((values > 0).sum()),
            })
    return pd.DataFrame(rows)


def pattern_test(maps: dict, networks: np.ndarray) -> pd.DataFrame:
    """Between-condition similarity against the within-condition reliability ceiling."""
    rng = np.random.default_rng(2026)
    rows = []
    for measure in MEASURES:
        subjects = sorted({k[0] for k in maps if k[2] == measure
                           and (k[0], "human", measure) in maps
                           and (k[0], "robot", measure) in maps})
        if len(subjects) < 5:
            continue
        for scope, mask in (("whole cortex", networks > 0),
                            ("auditory (Somatomotor B)", networks == AUDITORY)):
            within, between = {c: [] for c in CONDITIONS}, []
            for subject in subjects:
                # A subject only contributes if BOTH conditions give at least two runs, so the
                # within-condition lists stay aligned with `between` and with each other.
                halves, split = {}, {}
                for condition in CONDITIONS:
                    runs = [m[mask] for m in maps[(subject, condition, measure)]]
                    if len(runs) < 2:
                        halves = {}
                        break
                    order = rng.permutation(len(runs))
                    first = np.mean([runs[i] for i in order[: len(runs) // 2]], axis=0)
                    second = np.mean([runs[i] for i in order[len(runs) // 2:]], axis=0)
                    split[condition] = np.corrcoef(first, second)[0, 1]
                    halves[condition] = np.mean(runs, axis=0)
                if len(halves) == len(CONDITIONS):
                    for condition in CONDITIONS:
                        within[condition].append(split[condition])
                    between.append(np.corrcoef(halves["human"], halves["robot"])[0, 1])
            if len(between) < 5:
                continue
            if not between:
                continue
            # Spearman-Brown: the split-half value understates a full-set reliability
            reliability = np.array([2 * r / (1 + r) for r in
                                    np.mean([within["human"], within["robot"]], axis=0)])
            between = np.array(between)
            ceiling = np.sqrt(np.clip(reliability, 1e-6, None))    # attenuation-corrected ceiling
            gap = between - ceiling
            t = stats.ttest_1samp(gap, 0.0)
            rows.append({
                "measure": measure, "scope": scope, "n_subjects": len(between),
                "within_human": float(np.mean(within["human"])),
                "within_robot": float(np.mean(within["robot"])),
                "reliability": float(reliability.mean()),
                "ceiling": float(ceiling.mean()),
                "between": float(between.mean()),
                "between_sem": float(between.std(ddof=1) / np.sqrt(len(between))),
                "gap_below_ceiling": float(gap.mean()),
                "t": float(t.statistic), "p": float(t.pvalue),
                "d_z": float(gap.mean() / gap.std(ddof=1)),
            })
    return pd.DataFrame(rows)


def accuracy_null_tost(networks: np.ndarray) -> pd.DataFrame:
    """Was 'nothing in auditory cortex' ever established, or only unresolved?"""
    rows = []
    for name, label in (("simple_POOLED_model_(saw_both)", "cond_pooled (accuracy)"),
                        ("ne_condition", "NE condition (accuracy)")):
        path = MAPS / f"{name}.npz"
        if not path.exists():
            continue
        data = np.load(path, allow_pickle=True)
        values = data["per_subject"]
        tested = data["tested"] if "tested" in data else np.isfinite(values).all(0)
        for index, net in enumerate(range(1, 18)):
            mask = tested & (networks == net) & np.isfinite(values).all(0)
            if mask.sum() < 50:
                continue
            per_subject = values[:, mask].mean(axis=1)
            t = stats.ttest_1samp(per_subject, 0.0)
            rows.append({
                "map": label, "network": YEO17[net], "n_subjects": len(per_subject),
                "delta_z": float(per_subject.mean()), "p": float(t.pvalue),
                "p_tost": tost(per_subject, MARGIN),
                "min_equivalence_margin": float(
                    abs(per_subject.mean()) + stats.t.ppf(0.95, len(per_subject) - 1)
                    * per_subject.std(ddof=1) / np.sqrt(len(per_subject))),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    networks = np.load(YEO)

    print("Collecting measured responses ...", flush=True)
    maps, counts = collect()
    counts.to_csv(arguments.output_dir / "tr_counts.csv", index=False)

    print("\nAmplitude test ...", flush=True)
    amplitude = amplitude_test(maps, networks)
    amplitude.to_csv(arguments.output_dir / "amplitude.csv", index=False)
    for measure in [m for m in MEASURES if m in set(amplitude["measure"])]:
        block = amplitude[amplitude["measure"] == measure].sort_values("p")
        n_sig = int((block["p_holm"] < 0.05).sum())
        n_equiv = int((block["p_tost"] < 0.05).sum())
        print(f"\n  {measure} minus silence, human vs robot  (n={block['n_subjects'].iloc[0]})")
        print(f"    {n_sig}/17 networks differ at q<.05;  {n_equiv}/17 equivalent at {MARGIN}")
        for _, r in block.head(5).iterrows():
            print(f"    {r['network']:24s} H={r['human']:+.4f} R={r['robot']:+.4f} "
                  f"delta={r['delta']:+.4f} d_z={r['d_z']:+.2f} q={r['p_holm']:.3g}")
        auditory = block[block["network_id"] == AUDITORY].iloc[0]
        print(f"    -> AUDITORY  delta={auditory['delta']:+.4f} p={auditory['p']:.3g} "
              f"q={auditory['p_holm']:.3g} TOST p={auditory['p_tost']:.3g} "
              f"(needs margin {auditory['min_equivalence_margin']:.4f})")

    print("\nPattern test ...", flush=True)
    pattern = pattern_test(maps, networks)
    pattern.to_csv(arguments.output_dir / "pattern.csv", index=False)
    for _, r in pattern.iterrows():
        print(f"  {r['measure']:14s} {r['scope']:26s} within H/R {r['within_human']:.3f}/"
              f"{r['within_robot']:.3f}  ceiling {r['ceiling']:.3f}  between "
              f"{r['between']:.3f}±{r['between_sem']:.3f}  gap {r['gap_below_ceiling']:+.3f} "
              f"(t={r['t']:+.2f}, p={r['p']:.3g})")

    print("\nThe accuracy-side equivalence test is code/accuracy_null_tost.py.", flush=True)


if __name__ == "__main__":
    main()
