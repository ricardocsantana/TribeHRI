#!/usr/bin/env python
"""Transfer on input-driven accuracy (transfer cost net of the stimulus-independent floor).

Rauchbauer's HH and HR trials share one fixed schedule, so each model can learn a
condition-specific response to the schedule itself. To separate that from the
conversational input, every paired held-out-runs model is re-scored with ALL inputs
removed (the empty Shapley coalition, v(empty)), which estimates its stimulus-independent
accuracy. Input-driven accuracy is the full model minus that floor:

    full   = v(text, audio_operator, audio_participant, video)
    floor  = v(empty)
    input  = full - floor

all per participant, as Fisher-z averaged over vertices and then over the participant's
folds (paper Eq. 1 order: vertices within a run-set, then folds).

Cells (train -> test): h2h, r2h (test human) and r2r, h2r (test robot).
Contrasts, each on the floor and on the input-driven component:
    cost_test_human  = h2h - r2h          HR->HH cost (positive = matched better)
    cost_test_robot  = r2r - h2r          HH->HR cost (negative = mismatched better)
    asymmetry        = cost_test_human - cost_test_robot
Whole brain: paired t-test, d_z, count of participants in the stated direction.
Networks (Yeo-17): two-sided sign-flip permutation per network, Holm across 17.

Reads only outputs/interpretability/paired_{h2h,h2r,r2h,r2r}/.../fold-*/shapley_by_subject.npz,
so it runs from saved Shapley outputs with no checkpoint and no GPU.

    python net_of_floor.py --interp ROOT/outputs/interpretability --yeo YEO.npy --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy import stats

ARCH = "full_train_dual_audio_linear_fusion"
CELLS = ("h2h", "h2r", "r2h", "r2r")
CLIP = 0.999999
N_PERM = 200_000
YEO17 = {
    1: "Visual central", 2: "Visual peripheral", 3: "Somatomotor A", 4: "Somatomotor B",
    5: "Dorsal attention A", 6: "Dorsal attention B", 7: "Salience/VenAttn A",
    8: "Salience/VenAttn B", 9: "Limbic A", 10: "Limbic B", 11: "Control C",
    12: "Control A", 13: "Control B", 14: "Temporal parietal", 15: "Default C",
    16: "Default A", 17: "Default B",
}


def load_cell(interp: Path, cell: str, yeo: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Return subjects and an array (n_subj, 2 [floor, full], 18 [brain, net 1..17]) in Fisher z."""
    per_subject: dict[str, list[np.ndarray]] = {}
    files = sorted(glob.glob(str(interp / f"paired_{cell}" / "shapley_modality" / ARCH / "fold-*" / "shapley_by_subject.npz")))
    if len(files) != 5:
        raise SystemExit(f"{cell}: expected 5 folds, found {len(files)}")
    for path in files:
        d = np.load(path, allow_pickle=True)
        coalitions = [str(c) for c in d["coalitions"]]
        empty = coalitions.index("")
        full = max(range(len(coalitions)), key=lambda i: len(coalitions[i].split(",")) if coalitions[i] else 0)
        assert len(coalitions[full].split(",")) == 4, coalitions[full]
        values = d["coalition_values"]  # (n_subj, n_coalitions, n_vertices) of r
        for subject, row in zip([str(s) for s in d["subjects"]], values):
            z = np.arctanh(np.clip(row[[empty, full]], -CLIP, CLIP))  # (2, V)
            parts = [np.nanmean(z, axis=1)] + [np.nanmean(z[:, yeo == k], axis=1) for k in range(1, 18)]
            per_subject.setdefault(subject, []).append(np.stack(parts, axis=1))  # (2, 18)
    subjects = sorted(per_subject)
    return subjects, np.stack([np.mean(per_subject[s], axis=0) for s in subjects])


def sign_flip_p(x: np.ndarray, rng: np.random.Generator) -> float:
    x = x[np.isfinite(x)]
    observed = abs(x.mean())
    flips = rng.choice((-1.0, 1.0), size=(N_PERM, x.size))
    null = np.abs((flips * x).mean(axis=1))
    return float((1 + np.sum(null >= observed - 1e-15)) / (N_PERM + 1))


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def summarize(x: np.ndarray, direction: int) -> dict:
    t = stats.ttest_1samp(x, 0.0)
    return {"dz": float(x.mean()), "d_z": float(x.mean() / x.std(ddof=1)), "t": float(t.statistic),
            "p": float(t.pvalue), "n_dir": int(np.sum(np.sign(x) == direction)), "n": int(x.size)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interp", type=Path, required=True)
    ap.add_argument("--yeo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()
    yeo = np.load(args.yeo).astype(int).ravel()
    rng = np.random.default_rng(args.seed)

    data, subjects = {}, None
    for cell in CELLS:
        s, arr = load_cell(args.interp, cell, yeo)
        if subjects is not None and s != subjects:
            raise SystemExit(f"{cell}: participant set differs")
        subjects, data[cell] = s, arr
    comp = {"floor": {c: data[c][:, 0] for c in CELLS},
            "full": {c: data[c][:, 1] for c in CELLS}}
    comp["input"] = {c: comp["full"][c] - comp["floor"][c] for c in CELLS}

    def contrasts(v):
        human = v["h2h"] - v["r2h"]
        robot = v["r2r"] - v["h2r"]
        return {"cost_test_human": human, "cost_test_robot": robot, "asymmetry": human - robot}

    results = {"n_participants": len(subjects), "seed": args.seed, "n_perm": N_PERM, "whole_brain": {}, "networks": {}}
    rows = []
    for name, v in comp.items():
        for cname, x in contrasts(v).items():
            # direction: for costs, positive = matched model better
            results["whole_brain"][f"{name}/{cname}"] = summarize(x[:, 0], +1)
            if name in ("input", "full"):
                p = np.array([sign_flip_p(x[:, k], rng) for k in range(1, 18)])
                q = holm(p)
                net = [{"network": YEO17[k], "dz": float(x[:, k].mean()), "p": float(p[k - 1]), "q": float(q[k - 1]),
                        "n_pos": int(np.sum(x[:, k] > 0))} for k in range(1, 18)]
                results["networks"][f"{name}/{cname}"] = net
                for r in net:
                    rows.append(f"{name},{cname},{r['network']},{r['dz']:.6f},{r['p']:.6g},{r['q']:.6g},{r['n_pos']}")
    for k, c in enumerate(CELLS):
        results.setdefault("cell_means", {})[c] = {n: float(np.tanh(comp[n][c][:, 0]).mean()) for n in ("floor", "full")}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "net_of_floor.json").write_text(json.dumps(results, indent=1))
    (args.out / "net_of_floor_networks.csv").write_text(
        "component,contrast,network,dz,p,q_holm17,n_positive\n" + "\n".join(rows) + "\n")

    print(f"n = {len(subjects)} participants")
    for key, r in results["whole_brain"].items():
        print(f"  {key:<28} dz {r['dz']:+.4f}  d_z {r['d_z']:+.2f}  p {r['p']:.2g}  positive {r['n_dir']}/{r['n']}")
    for key in ("input/cost_test_human", "input/cost_test_robot"):
        net = results["networks"][key]
        sig = [r["network"] for r in net if r["q"] < .05]
        top = sorted(net, key=lambda r: -abs(r["dz"]))[:4]
        print(f"  {key}: {len(sig)}/17 networks q<.05; largest |dz|: " +
              ", ".join(f"{r['network']} {r['dz']:+.4f} (q={r['q']:.2g})" for r in top))


if __name__ == "__main__":
    main()
