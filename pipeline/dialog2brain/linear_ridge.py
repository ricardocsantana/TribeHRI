from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .data import RunData, RunKey, load_run, resolve_path
from .metrics import evaluate_prediction, state_mask, write_eval_rows
from .ridge import (
    Standardizer,
    banded_fit_predict,
    fit_predict,
    per_voxel_alpha_fit_predict,
    scale_groups,
    select_alpha,
    select_banded_shared,
)


def _parse_key(run_id: str) -> RunKey:
    subject = run_id.split("_", 1)[0]
    return RunKey(subject=subject, stem=run_id)


def _load_split(path: Path, fold: int) -> dict[str, list[RunKey]]:
    manifest = json.loads(path.read_text())
    row = next(item for item in manifest["folds"] if int(item["fold"]) == fold)
    return {name: [_parse_key(run_id) for run_id in row[name]] for name in ("train", "validation", "test")}


def _delay_matrix(x: np.ndarray, delays: list[int] | None) -> np.ndarray:
    """FIR delays for ONE contiguous run: (T, D) -> (T, D * n_delays).

    Same construction as himalaya's Delayer (used by voxelwise_tutorials, and
    copied by zada's SplitDelayer). Applied per run *before* any state/FD
    masking, so lagged features never bleed across run boundaries or across
    gaps left by dropped TRs. Delays are in samples on the 1 Hz export grid,
    i.e. in seconds; the target already carries a 5 s HRF shift, so the window
    should be centred near zero.
    """
    if not delays:
        return x
    n_samples, n_features = x.shape
    out = np.zeros((n_samples, n_features * len(delays)), dtype=x.dtype)
    for index, delay in enumerate(delays):
        beg, end = index * n_features, (index + 1) * n_features
        if delay == 0:
            out[:, beg:end] = x
        elif delay > 0:
            out[delay:, beg:end] = x[:-delay]
        else:
            out[: -abs(delay), beg:end] = x[abs(delay) :]
    return out


def _concat_features(
    run: RunData, modalities: list[str], delays: list[int] | None = None
) -> np.ndarray:
    # Delay within each band so the per-band column blocks stay contiguous for
    # the ColumnKernelizer slices.
    return np.concatenate(
        [_delay_matrix(run.features[name], delays) for name in modalities], axis=1
    )


def _group_sizes(
    run: RunData, modalities: list[str], delays: list[int] | None = None
) -> list[int]:
    scale = len(delays) if delays else 1
    return [int(run.features[name].shape[1]) * scale for name in modalities]


def _xy_runid(
    run: RunData,
    modalities: list[str],
    run_index: int,
    eval_state: str = "all",
    delays: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masked (x, y) for one run plus a run-index array for run-grouped CV."""
    x, y = _xy(run, modalities, eval_state, delays)
    return x, y, np.full(x.shape[0], run_index, dtype=np.int32)


def _xy(
    run: RunData,
    modalities: list[str],
    eval_state: str = "all",
    delays: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    mask = state_mask(run.states, eval_state)
    mask &= ~(run.y == 0).all(axis=1)
    if run.valid is not None:  # FD-mask (brain_denoised only); None -> no TR dropped
        mask &= run.valid
    # Delays are applied on the full contiguous run inside _concat_features,
    # then the mask selects rows.
    return _concat_features(run, modalities, delays)[mask], run.y[mask]


def _load_network_ids(config: dict[str, Any]) -> np.ndarray | None:
    raw = config.get("paths", {}).get("yeo17_network_ids")
    if not raw:
        return None
    path = resolve_path(config, raw)
    return np.load(path) if path.exists() else None


def _split_file(config: dict[str, Any], dataset: str) -> Path:
    # Mirrors tribe_finetune.py's _split_file (duplicated, not imported, to avoid a
    # circular import -- tribe_finetune.py already imports _load_split from this
    # module). Additive: paper.yaml never sets splits.dataset_defaults, and the
    # dialog2brain*/marseille* prefix rule is unchanged, so existing callers
    # (dataset="dialog2brain", the only value this function previously supported
    # via its hardcoded path) resolve to the exact same file as before.
    overrides = config.get("splits", {}).get("dataset_defaults", {})
    if dataset in overrides:
        split_name = overrides[dataset]
    else:
        split_name = "dialog2brain_tribe_10fold" if dataset.startswith("dialog2brain") else "marseille_transfer_10fold"
    return resolve_path(config, config["splits"]["output_dir"]) / f"{split_name}.json"


def run_condition(config: dict[str, Any], *, condition: str, fold: int, output_dir: Path, dataset: str = "dialog2brain") -> dict[str, Any]:
    modalities = condition.split("+")
    # Linear ridge is now 10-fold, same seed/dataset as TRIBE fine-tuning, so it
    # reuses that split file rather than a separate dialog2brain_linear_*fold one.
    # dialog2brain_denoised shares the same split (same run stems).
    split_path = _split_file(config, dataset)
    split = _load_split(split_path, fold)
    all_keys = sorted({key.id: key for keys in split.values() for key in keys}.values())
    runs = {key.id: load_run(config, dataset, key, modalities) for key in all_keys}
    train_ids = {key.id for key in split["train"]}
    val_ids = {key.id for key in split["validation"]}
    test_ids = {key.id for key in split["test"]}
    by_subject: dict[str, list[RunData]] = {}
    for run in runs.values():
        by_subject.setdefault(run.key.subject, []).append(run)

    method = str(config["linear"].get("method", "banded"))
    banded_cfg = config["linear"].get("banded", {})
    ridge_alphas = [float(value) for value in config["linear"]["ridge_alphas"]]
    # FIR delays in samples on the 1 Hz export grid (= seconds). Empty/absent
    # means no delays. The target already carries a 5 s HRF shift, so a window
    # centred on zero lets each vertex fine-tune its own lag and recover the
    # response shape, which a single fixed shift cannot.
    backend_name = str(config["linear"].get("backend", "numpy"))
    delays = config["linear"].get("delays") or None
    if delays:
        delays = [int(value) for value in delays]
    # single_group collapses all modalities into ONE banded group: with one
    # group there is no gamma to weight, so stage-2 hyper_gradient becomes
    # per-vertex *continuous* alpha with NO banding. Isolates the continuous-
    # alpha effect from the banding effect.
    single_group = bool(config["linear"].get("banded", {}).get("single_group", False))
    # Restrict TRAINING to one conversational state (comprehension/production/...);
    # "all" keeps every TR and reproduces the unified baseline. The mask is applied
    # after FIR delays (built on the full contiguous run inside _concat_features),
    # so lagged features still carry cross-state context -- the linear analog of
    # TRIBE's state-mask regimes, which exclude non-matching TRs from the loss but
    # not from the input window. Evaluation is unchanged: the model still predicts
    # every test TR and is scored on every eval_state.
    train_state = str(config["linear"].get("train_state", "all"))

    rows = []
    network_ids = _load_network_ids(config)
    # State-masked training gets its own condition label / output dir so it never
    # collides with the all-TR baseline during aggregation.
    condition_label = condition if train_state == "all" else f"{condition}__train-{train_state}"
    run_dir = output_dir / condition_label / f"fold-{fold}"
    run_dir.mkdir(parents=True, exist_ok=True)

    standardize_x = bool(config["linear"].get("standardize_x", True))
    fit_intercept = bool(config["linear"].get("fit_intercept", True))
    alpha: float | str
    gamma = None  # shared group weights, only for method == banded_shared
    if method in ("banded", "per_voxel_alpha"):
        # No global hyperparameter: both fit per subject with a run-grouped
        # inner CV below (banded = per-vertex alpha+gamma; per_voxel_alpha =
        # per-vertex alpha only, the standard VEM baseline).
        alpha = method
    else:
        tuning = []
        for subject_runs in by_subject.values():
            train = [run for run in subject_runs if run.key.id in train_ids]
            val = [run for run in subject_runs if run.key.id in val_ids]
            if not train or not val:
                continue
            x_train, y_train = zip(*[_xy(run, modalities, train_state, delays=delays) for run in train])
            x_val, y_val = _xy(val[0], modalities, train_state, delays=delays)
            if len(x_val):
                tuning.append((np.concatenate(x_train), np.concatenate(y_train), x_val, y_val))
        if method == "banded_shared":
            # Option B: one (gamma, alpha) shared across subjects, chosen by
            # cross-subject validation (pools the per-modality weighting over all
            # subjects instead of ~2 runs each), then per-subject refit below.
            any_run = next(iter(by_subject.values()))[0]
            bs_cfg = config["linear"].get("banded_shared", {})
            gamma, alpha, bs_scores = select_banded_shared(
                tuning,
                ridge_alphas,
                group_sizes=_group_sizes(any_run, modalities, delays),
                n_gamma=int(bs_cfg.get("n_gamma", 16)),
                standardize_x=standardize_x,
                fit_intercept=fit_intercept,
                seed=int(bs_cfg.get("seed", 0)),
            )
            (run_dir / "banded_shared_selection.json").write_text(
                json.dumps(
                    {"gamma": gamma.tolist(), "alpha": alpha, "modalities": modalities},
                    indent=2,
                )
                + "\n"
            )
        else:
            alpha, alpha_scores = select_alpha(
                tuning, ridge_alphas, standardize_x=standardize_x, fit_intercept=fit_intercept
            )
            (run_dir / "alpha_scores.json").write_text(json.dumps(alpha_scores, indent=2, sort_keys=True) + "\n")
    # Pooled cross-subject train set (every run in train_ids, any subject) -- the
    # fallback used below for a subject with zero runs of their own outside the
    # test set. Under the original non-LOSO splits every test subject also has
    # some of their own runs in train_ids, so this fallback is never reached and
    # behavior is unchanged; under a genuine leave-subject-out split a held-out
    # subject has NONE of their own runs in train_ids, so without this fallback
    # every subject hits the old `if not tests or not train: continue` and the
    # fold silently emits 0 rows (see tribehri-linear-baseline-two-defects memory).
    pooled_train_runs = [run for run in runs.values() if run.key.id in train_ids]
    for subject, subject_runs in by_subject.items():
        tests = [run for run in subject_runs if run.key.id in test_ids]
        own_train = [run for run in subject_runs if run.key.id not in test_ids]
        train = own_train if own_train else pooled_train_runs
        if not tests or not train:
            continue
        # Evaluate every held-out test run for this subject (LOSO subjects can have
        # many), not just the first -- fit once per subject and predict the whole
        # concatenated test block, then split back per run for scoring. Reduces to
        # the original single-test-run behavior byte-for-byte when len(tests)==1.
        x_test_parts = [_concat_features(t, modalities, delays) for t in tests]
        test_lengths = [len(part) for part in x_test_parts]
        x_test_all = np.concatenate(x_test_parts)
        if method == "banded":
            parts = [_xy_runid(run, modalities, i, train_state, delays=delays) for i, run in enumerate(train)]
            x_train = np.concatenate([p[0] for p in parts])
            y_train = np.concatenate([p[1] for p in parts])
            run_ids = np.concatenate([p[2] for p in parts])
            # Per-group StandardScaler lives inside the banded pipeline, so
            # x_test_all is passed unstandardized here.
            _gs = _group_sizes(tests[0], modalities, delays)
            if single_group:
                _gs = [sum(_gs)]
            prediction, deltas = banded_fit_predict(
                x_train,
                y_train,
                x_test_all,
                group_sizes=_gs,
                run_ids=run_ids,
                alphas=ridge_alphas,
                n_iter=int(banded_cfg.get("n_iter", 20)),
                n_targets_batch=int(banded_cfg.get("n_targets_batch", 500)),
                max_cv_splits=int(banded_cfg.get("max_cv_splits", 5)),
                random_state=int(banded_cfg.get("random_state", 0)),
                two_stage=bool(banded_cfg.get("two_stage", False)),
                perc_top_voxels=float(banded_cfg.get("perc_top_voxels", 60.0)),
                hg_max_iter=int(banded_cfg.get("hg_max_iter", 10)),
                stage2_cv=int(banded_cfg.get("stage2_cv", 5)),
                backend_name=backend_name,
            )
            np.save(run_dir / f"{subject}_deltas.npy", deltas)
        elif method == "per_voxel_alpha":
            parts = [_xy_runid(run, modalities, i, train_state, delays=delays) for i, run in enumerate(train)]
            x_train = np.concatenate([p[0] for p in parts])
            y_train = np.concatenate([p[1] for p in parts])
            run_ids = np.concatenate([p[2] for p in parts])
            prediction, best_alphas = per_voxel_alpha_fit_predict(
                x_train,
                y_train,
                x_test_all,
                run_ids=run_ids,
                alphas=ridge_alphas,
                max_cv_splits=int(banded_cfg.get("max_cv_splits", 5)),
                n_targets_batch=int(banded_cfg.get("n_targets_batch", 500)),
                standardize_x=standardize_x,
                backend_name=backend_name,
            )
            np.save(run_dir / f"{subject}_best_alphas.npy", best_alphas)
        else:
            x_train, y_train = zip(*[_xy(run, modalities, train_state, delays=delays) for run in train])
            x_train = np.concatenate(x_train)
            y_train = np.concatenate(y_train)
            if standardize_x:
                scaler = Standardizer.fit(x_train)
                x_train = scaler.transform(x_train)
                x_test_all = scaler.transform(x_test_all)
            if method == "banded_shared":
                # Reweight each modality group by sqrt(gamma) (shared across
                # subjects), then plain ridge with the shared alpha.
                group_sizes = _group_sizes(tests[0], modalities, delays)
                x_train = scale_groups(x_train, group_sizes, gamma)
                x_test_all = scale_groups(x_test_all, group_sizes, gamma)
            prediction = fit_predict(x_train, y_train, x_test_all, alpha=alpha, fit_intercept=fit_intercept)
        if config["linear"].get("save_predictions", False):
            np.save(run_dir / f"{subject}_prediction.npy", prediction)
        offset = 0
        for test_run, n in zip(tests, test_lengths):
            pred_slice = prediction[offset : offset + n]
            offset += n
            rows.extend(
                evaluate_prediction(
                    test_run.y,
                    pred_slice,
                    states=test_run.states,
                    eval_states=config["evaluation"]["eval_states"],
                    network_ids=network_ids,
                    valid=test_run.valid,
                    metadata={
                        "family": "linear_ridge",
                        "condition": condition_label,
                        "dataset": dataset,
                        "subject": subject,
                        "run": test_run.key.id,
                        "fold": fold,
                        "seed": "",
                        "alpha": alpha,
                        "train_state": train_state,
                        "modalities": ",".join(modalities),
                    },
                )
            )
    write_eval_rows(run_dir / "metrics.csv", rows)
    from .wandb_utils import log_summary

    log_summary(config, family="linear_ridge", condition=condition_label, fold=fold, rows=rows, extra={"alpha": alpha})
    return {"condition": condition_label, "fold": fold, "alpha": alpha, "train_state": train_state, "rows": len(rows), "output": str(run_dir)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one linear ridge ablation fold.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--condition", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--dataset", default="dialog2brain")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/linear_ridge"))
    parser.add_argument(
        "--method",
        choices=["banded", "single_alpha", "banded_shared", "per_voxel_alpha"],
        default=None,
        help="Override config linear.method: single_alpha=one global alpha; "
        "per_voxel_alpha=standard VEM (alpha per vertex, per subject); "
        "banded=Option A (per-vertex alpha+gamma); banded_shared=Option B.",
    )
    parser.add_argument(
        "--n-iter", type=int, default=None,
        help="Override config linear.banded.n_iter (random-search samples).",
    )
    parser.add_argument(
        "--two-stage", default=None, choices=["true", "false"],
        help="Override config linear.banded.two_stage.",
    )
    parser.add_argument(
        "--single-group", default=None, choices=["true", "false"],
        help="Collapse all modalities into one band (continuous per-vertex alpha, no banding).",
    )
    parser.add_argument(
        "--backend",
        default=None,
        choices=["numpy", "torch", "torch_cuda"],
        help="Override config linear.backend (himalaya backend).",
    )
    parser.add_argument(
        "--delays",
        default=None,
        help="Comma-separated FIR delays in seconds (1 Hz grid), e.g. '-3,-2,-1,0,1,2,3'. "
        "Overrides config linear.delays; 'none' disables.",
    )
    parser.add_argument(
        "--train-state",
        default=None,
        choices=["all", "production", "comprehension", "none", "overlap"],
        help="Restrict TRAINING to one conversational state (fit on matching TRs "
        "only; FIR context preserved). Overrides config linear.train_state. "
        "Evaluation still scores every eval_state; the run is written to a "
        "'<condition>__train-<state>' output dir so it never clobbers the "
        "all-TR baseline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.method is not None:
        config["linear"]["method"] = args.method
    if args.n_iter is not None:
        config["linear"].setdefault("banded", {})["n_iter"] = args.n_iter
    if args.two_stage is not None:
        config["linear"].setdefault("banded", {})["two_stage"] = args.two_stage == "true"
    if args.single_group is not None:
        config["linear"].setdefault("banded", {})["single_group"] = args.single_group == "true"
    if args.backend is not None:
        config["linear"]["backend"] = args.backend
    if args.train_state is not None:
        config["linear"]["train_state"] = args.train_state
    if args.delays is not None:
        config["linear"]["delays"] = (
            [] if args.delays.strip().lower() in ("none", "")
            else [int(v) for v in args.delays.split(",")]
        )
    output_dir = resolve_path(config, args.output_dir)
    print(json.dumps(run_condition(config, condition=args.condition, fold=args.fold, output_dir=output_dir, dataset=args.dataset), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
