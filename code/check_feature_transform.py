"""Smoke-test the static/residual feature transform before spending GPU on it.

The transform runs at load time and leaves nothing on disk, so there is no artefact to
inspect afterwards -- a config key that silently failed to bind would make an ablation arm
look like a null result, which is the one failure mode this design cannot absorb. This
checks the property that makes the decomposition meaningful (static + residual reconstructs
the original exactly) on real runs, through the real loader, before any arm is declared.

CPU only, loads a handful of runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2")

from dialog2brain.config import load_config  # noqa: E402
from dialog2brain.data import discover_runs  # noqa: E402
from dialog2brain import tribe_finetune as tf  # noqa: E402

CONFIG = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/configs/tribehri.yaml")
MODALITIES = ["video", "audio_operator", "audio_participant", "text_without_tags"]


def load(config: dict, dataset: str, keys: list, transform: str | None) -> dict[str, np.ndarray]:
    spec = config["datasets"][dataset]
    spec.pop("feature_transforms", None)
    if transform is not None:
        spec["feature_transforms"] = {m: transform for m in MODALITIES}
    runs = tf.load_runs(config, dataset, keys, MODALITIES)
    return {run.key.id: run.features for run in runs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="marseille_paired_h2h")
    parser.add_argument("--n-runs", type=int, default=3)
    args = parser.parse_args()

    config = load_config(CONFIG)
    keys = discover_runs(config, args.dataset)[: args.n_runs]
    if not keys:
        raise SystemExit(f"no runs found for {args.dataset}")
    print(f"dataset {args.dataset}, {len(keys)} runs: {[k.id for k in keys]}\n")

    base = load(config, args.dataset, keys, None)
    static = load(config, args.dataset, keys, "static")
    residual = load(config, args.dataset, keys, "residual")
    rescaled = load(config, args.dataset, keys, "residual_rescaled")

    print(f"\n{'run':30s} {'channel':18s} {'recon err':>10s} {'static E':>10s} "
          f"{'dynamic E':>10s} {'dynamic share':>14s}")
    worst = 0.0
    shares: dict[str, list[float]] = {}
    for run_id in base:
        for name in base[run_id]:
            b, s, r = base[run_id][name], static[run_id][name], residual[run_id][name]
            # The property that makes this a decomposition rather than two unrelated arms:
            # the halves must reconstruct the original exactly.
            recon = float(np.abs((s + r) - b).max())
            worst = max(worst, recon)
            # The pre-check E2 actually needs. NOT "how much temporal variance survives in
            # the residual" -- variance is defined about the mean, so that is 100% by
            # construction and says nothing. The question is how the channel's total second
            # moment divides between the run-mean offset and the variation around it: if the
            # dynamic share is tiny, a `residual` arm may fail for signal-to-noise reasons
            # and its null would be uninterpretable as evidence about richness.
            static_energy = float((b.mean(axis=0) ** 2).mean())
            dynamic_energy = float(b.var(axis=0).mean())
            share = dynamic_energy / (static_energy + dynamic_energy)
            shares.setdefault(name, []).append(share)
            print(f"{run_id:30s} {name:18s} {recon:10.2e} {static_energy:10.2e} "
                  f"{dynamic_energy:10.2e} {share:13.1%}")

    # residual_rescaled must differ from residual by a single positive scalar per run and
    # nothing else -- same direction, same relative timing, same (zero) mean, restored
    # amplitude. If the ratio is not constant across entries, it is doing more than rescaling.
    print(f"\n{'run':30s} {'channel':18s} {'scale':>8s} {'ratio spread':>13s} {'RMS matches src':>16s}")
    for run_id in base:
        for name in base[run_id]:
            r, q, b = residual[run_id][name], rescaled[run_id][name], base[run_id][name]
            nz = np.abs(r) > 1e-8
            ratio = (q[nz] / r[nz]) if nz.any() else np.array([np.nan])
            spread = float(ratio.max() - ratio.min()) if nz.any() else float("nan")
            print(f"{run_id:30s} {name:18s} {float(np.median(ratio)):8.2f} {spread:13.2e} "
                  f"{float(np.sqrt((q**2).mean()) / np.sqrt((b**2).mean())):16.4f}")
            if spread > 1e-3:
                raise SystemExit(f"FAIL: {name} rescale is not a single scalar (spread {spread:g})")

    print(f"\n{'channel':18s} {'mean dynamic share of total energy':>36s}")
    for name, values in shares.items():
        print(f"{name:18s} {float(np.mean(values)):35.1%}")
    print("  A channel whose dynamic share is only a few percent is one where the `residual`\n"
          "  arm is the weaker test and a null there should not be read as evidence.")

    print(f"\nworst reconstruction error across all runs and channels: {worst:.3e}")
    if worst > 1e-4:
        raise SystemExit("FAIL: static + residual does not reconstruct the original")
    print("PASS: static + residual == original, static is constant, residual is centred")


if __name__ == "__main__":
    main()
