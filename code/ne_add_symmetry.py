"""Does NeuroEngage show the same add-gain asymmetry Marseille does?

Marseille's symmetry test is paired: the same 25 people supply both gains. NeuroEngage's two
conditions are different cohorts, so the same comparison there is UNPAIRED and correspondingly
weaker. It is still worth running for one reason: pooling in NeuroEngage adds runs belonging to
people the model is not tested on, so it cannot enlarge a tested participant's own readout -- which
means whatever gain remains is closer to a pure information/trunk effect than Marseille's total
gain, where the readout term dominates. The two quantities are not identical and should not be
compared as if they were; what is comparable is whether either corpus shows an ASYMMETRY.

LOSO block added 2026-09-15.  The LOSO row is the one that reads as a striking asymmetry in the
results write-up (+21.2% predicting human against +1.8% predicting robot) and the one most likely
to be over-read, because it looks backwards twice over: the robot column receives MORE extra data
(+147% vs +68%, 26 new participants vs 19) and receives it from the partner that supplies more
variation, yet gains nothing.  Three diagnostics are therefore printed alongside the mean:

  * the Welch test on the two columns' gains, i.e. whether the asymmetry resolves at all;
  * the MEDIAN gain and a sign test, because the human column's gain distribution is strongly
    right-skewed and the mean is not a typical participant;
  * leave-one-out on the mean, to show how much of it rides on single participants.

Denominators differ between the columns (z = 0.077 human, 0.102 robot) because the two cohorts
are different people, so percentage gains are NOT comparable across columns and are printed only
against each column's own baseline.

Reads outputs/tables/*_subject_means.csv only.  CPU, nothing retrained.
"""
import csv
import numpy as np
from scipy import stats

FT = "full_train_dual_audio_linear_fusion"
BOOTSTRAP = 20000
SEED = 2026


def series(prefix, dataset, condition=FT):
    out = {}
    for r in csv.DictReader(open(f"outputs/tables/{prefix}_subject_means.csv")):
        if (r["dataset"] == dataset and r["condition"] == condition
                and r["network"] == "all" and r["eval_state"] == "all"
                and r["metric"] == "vertexwise_correlation"):
            out[r["subject"]] = float(r["value"])
    return out


z = lambda d: {k: np.arctanh(min(max(v, -0.999999), 0.999999)) for k, v in d.items()}


def gain(pooled, pure, prefix="loro"):
    """Per-subject pooled - pure in Fisher-z, plus the pure arm's mean (the denominator).

    `pooled` and `pure` are either a dataset name (LORO arms, condition = FT) or a
    (dataset, condition) pair (LOSO arms, which are addressed by their eval-only condition
    and must be the *_avgsubj rows -- the plain rows score held-out subjects through an
    untrained readout row and understate every LOSO cell).
    """
    def pull(spec):
        return z(series(prefix, *spec) if isinstance(spec, tuple) else series(prefix, spec))
    a, b = pull(pooled), pull(pure)
    shared = sorted(set(a) & set(b))
    return np.array([a[k] - b[k] for k in shared]), float(np.mean([b[k] for k in shared]))


def boot(values, statistic, rng):
    draws = rng.choice(values, size=(BOOTSTRAP, len(values)), replace=True)
    return np.percentile(statistic(draws, axis=1), [2.5, 97.5])


def report(label, g, base, rng):
    positive = int((g > 0).sum())
    sign_p = 2 * min(stats.binom.cdf(positive, len(g), 0.5),
                     stats.binom.sf(positive - 1, len(g), 0.5))
    lo, hi = boot(g, np.mean, rng)
    mlo, mhi = boot(g, np.median, rng)
    loo = np.array([np.mean(np.delete(g, i)) for i in range(len(g))])
    print(f"  {label}")
    print(f"    n={len(g):2d}  baseline z={base:.4f}")
    print(f"    mean   dz={g.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  = {100*g.mean()/base:+.1f}% of baseline"
          f"   t={stats.ttest_1samp(g, 0.0).statistic:+.2f} p={stats.ttest_1samp(g, 0.0).pvalue:.3f}")
    print(f"    median dz={np.median(g):+.4f} [{mlo:+.4f},{mhi:+.4f}]  = {100*np.median(g)/base:+.1f}% of baseline")
    print(f"    {positive}/{len(g)} improve, sign test p={min(1.0, sign_p):.3f}")
    print(f"    leave-one-out mean range {loo.min():+.4f} .. {loo.max():+.4f}")


def symmetry(g_human, g_robot):
    t = stats.ttest_ind(g_human, g_robot, equal_var=False)
    pooled_sd = np.sqrt((g_human.var(ddof=1) + g_robot.var(ddof=1)) / 2)
    print(f"  ASYMMETRY (human column - robot column): {g_human.mean() - g_robot.mean():+.4f}"
          f"   Welch t={t.statistic:+.2f}  df={t.df:.1f}  p={t.pvalue:.3f}"
          f"  g={(g_human.mean()-g_robot.mean())/pooled_sd:+.2f}")


rng = np.random.default_rng(SEED)

print("=== NeuroEngage LORO (held-out runs) — different people in each column, unpaired ===")
gh, base_h = gain("neuroengage_loro_b2h", "neuroengage_loro_h2h")
gr, base_r = gain("neuroengage_loro_b2r", "neuroengage_loro_r2r")
report("+robot runs -> predicting human", gh, base_h, rng)
report("+human runs -> predicting robot", gr, base_r, rng)
symmetry(gh, gr)

print("\n=== NeuroEngage LOSO (held-out participants) — the row that reads as an asymmetry ===")
gh_l, base_hl = gain(("neuroengage_pooled_b2h", "ne_pooled_b2h_avgsubj"),
                     ("dialog2brain_loso", "ne_hh_loso_avgsubj"), prefix="transfer2")
gr_l, base_rl = gain(("neuroengage_pooled_b2r", "ne_pooled_b2r_avgsubj"),
                     ("neuroengage_robot", "s2_ne_robot_avgsubj"), prefix="transfer2")
report("+robot runs -> predicting human", gh_l, base_hl, rng)
report("+human runs -> predicting robot", gr_l, base_rl, rng)
symmetry(gh_l, gr_l)

print("\n  Context for the human column's headroom (Experiment 2, same held-out human runs):")
for label, spec in (("human-trained (h2h)", ("dialog2brain_loso", "ne_hh_loso_avgsubj")),
                    ("robot-trained (r2h)", ("dialog2brain_loso", "s2rev_zeroshot_dialog2brain"))):
    values = list(series("transfer2", *spec).values())
    print(f"    {label:22s} r={np.mean(values):.4f}  n={len(values)}")
print("    -> the human-only arm is not the better model even on its own test data, so the")
print("       pooled gain in that column is headroom in a weak baseline, not robot informativeness.")

print("\nFor comparison, Marseille (paired, same 25 people): +0.0177, p=.0009, 18/25")
print("Marseille information term (total data held constant): human +0.0020 (13/25), robot +0.0199 (24/25)")
