"""Check the circular_shift transform through the real loader before training on it.

For a few runs of each shifted arm: every channel equals np.roll of the untransformed channel,
all channels of a run are shifted by the same fraction of their length (cross-modal alignment
kept), the shift is 1/3-2/3 of the run, the brain target is untouched, and the shifted
features are decorrelated from the originals at lag 0.
"""
import sys
import numpy as np
sys.path.insert(0, "/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2")
from pathlib import Path
from dialog2brain.config import load_config
from dialog2brain.data import discover_runs
from dialog2brain import tribe_finetune as tf

CONFIG = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/configs/tribehri.yaml")
MODS = ["video", "audio_operator", "audio_participant", "text_without_tags"]
fail = False
for base, shifted in [("marseille_paired_h2h", "marseille_paired_h2h_cshift"),
                      ("neuroengage_loro_h2h", "neuroengage_loro_h2h_cshift")]:
    config = load_config(CONFIG)
    keys = discover_runs(config, base)[:4]
    a = tf.load_runs(config, base, keys, MODS)
    b = tf.load_runs(config, shifted, keys, MODS)
    print(f"\n{base} vs {shifted}: {[k.id for k in keys]}")
    for ra, rb in zip(a, b):
        assert ra.key == rb.key
        same_y = np.array_equal(ra.y, rb.y)
        fracs = []
        for name in ra.features:
            fa, fb = ra.features[name], rb.features[name]
            T = fa.shape[0]
            shift = next((s for s in range(1, T) if np.array_equal(np.roll(fa, s, axis=0), fb)), None)
            if shift is None:
                print(f"  FAIL {ra.key.id} {name}: not a roll of the original"); fail = True; continue
            fracs.append(shift / T)
            x = fa.reshape(T, -1).mean(1); y = fb.reshape(T, -1).mean(1)
            r0 = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
            print(f"  {ra.key.id:28s} {name:18s} T={T:5d} shift={shift:5d} ({shift/T:.3f})  r(lag0, channel mean)={r0:+.2f}")
        spread = max(fracs) - min(fracs) if fracs else 1
        ok = same_y and fracs and 1/3 - 0.01 <= min(fracs) and max(fracs) <= 2/3 + 0.01 and spread < 0.02
        verdict = "OK" if ok else "FAIL"
        print(f"  -> brain untouched={same_y}, fraction spread across channels={spread:.4f}, {verdict}")
        fail |= not ok
print("\nFAIL" if fail else "\nPASS: circular_shift is a per-run roll, same fraction for every channel, brain untouched")
sys.exit(1 if fail else 0)
