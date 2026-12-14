from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .metrics import vertex_correlations


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        mean = values.mean(axis=0, keepdims=True)
        std = values.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        return cls(mean, std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.nan_to_num((values - self.mean) / self.std).astype(np.float32)


def fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, *, alpha: float, fit_intercept: bool) -> np.ndarray:
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    if fit_intercept:
        x_mean = x_train.mean(axis=0, keepdims=True)
        y_mean = y_train.mean(axis=0, keepdims=True)
        x_train = x_train - x_mean
        x_test = x_test - x_mean
        y_train = y_train - y_mean
    else:
        y_mean = 0.0
    if x_train.shape[1] <= x_train.shape[0]:
        beta = np.linalg.solve(x_train.T @ x_train + alpha * np.eye(x_train.shape[1]), x_train.T @ y_train)
        pred = x_test @ beta
    else:
        dual = np.linalg.solve(x_train @ x_train.T + alpha * np.eye(x_train.shape[0]), y_train)
        pred = x_test @ x_train.T @ dual
    return (pred + y_mean).astype(np.float32)


def select_alpha(splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], alphas: list[float], *, standardize_x: bool, fit_intercept: bool) -> tuple[float, dict[str, float]]:
    scores: dict[str, float] = {}
    for alpha in alphas:
        fold_scores = []
        for x_train, y_train, x_val, y_val in splits:
            if standardize_x:
                scaler = Standardizer.fit(x_train)
                x_train = scaler.transform(x_train)
                x_val = scaler.transform(x_val)
            pred = fit_predict(x_train, y_train, x_val, alpha=alpha, fit_intercept=fit_intercept)
            fold_scores.append(float(np.nanmean(vertex_correlations(y_val, pred))))
        scores[str(alpha)] = float(np.nanmean(fold_scores))
    best = max(alphas, key=lambda value: scores[str(value)])
    return float(best), scores


def per_voxel_alpha_fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    run_ids: np.ndarray,
    alphas: list[float],
    max_cv_splits: int = 5,
    n_targets_batch: int = 500,
    standardize_x: bool = True,
    backend_name: str = "numpy",
) -> tuple[np.ndarray, np.ndarray]:
    """Standard voxelwise-encoding plain ridge: a single feature space, with the
    regularization alpha selected **independently per vertex** (himalaya
    ``KernelRidgeCV`` -> ``best_alphas_`` of shape (n_targets,)), fit per subject
    with a run-grouped inner CV. This is the field-standard VEM baseline: it
    keeps per-vertex adaptivity (vertices differ in SNR) without banded ridge's
    per-vertex group-weight search.

    Returns (prediction (n_test, V), best_alphas (V,)).
    """
    from himalaya.backend import set_backend
    from himalaya.kernel_ridge import KernelRidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    backend = set_backend(backend_name, on_error="warn")
    run_ids = np.asarray(run_ids)
    n_runs = len(np.unique(run_ids))
    if n_runs >= 2:
        n_splits = int(min(max_cv_splits, n_runs))
        cv = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(run_ids)), groups=run_ids))
    else:
        cv = 2

    model = KernelRidgeCV(
        kernel="linear",
        alphas=np.asarray(alphas, dtype=np.float64),
        cv=cv,
        solver_params=dict(n_targets_batch=n_targets_batch),
    )
    steps = []
    if standardize_x:
        steps.append(StandardScaler(with_mean=True, with_std=True))
    steps.append(model)
    pipeline = make_pipeline(*steps)

    pipeline.fit(x_train.astype(np.float32), y_train.astype(np.float32))
    prediction = np.asarray(
        backend.to_numpy(pipeline.predict(x_test.astype(np.float32))), dtype=np.float32
    )
    best_alphas = np.asarray(backend.to_numpy(model.best_alphas_), dtype=np.float32)
    return prediction, best_alphas


def scale_groups(x: np.ndarray, group_sizes: list[int], gamma: np.ndarray) -> np.ndarray:
    """Multiply each modality group's columns by sqrt(gamma_i).

    Banded ridge with fixed group weights reduces to plain ridge on these
    reweighted features, so Option B reuses fit_predict/select_alpha.
    """
    out = np.asarray(x, dtype=np.float64).copy()
    start = 0
    for size, weight in zip(group_sizes, gamma):
        out[:, start : start + size] *= math.sqrt(max(float(weight), 0.0))
        start += size
    return out


def select_banded_shared(
    splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    alphas: list[float],
    *,
    group_sizes: list[int],
    n_gamma: int = 16,
    standardize_x: bool,
    fit_intercept: bool,
    seed: int = 0,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Option B: pick ONE (gamma, alpha) shared across subjects by cross-subject
    validation. gamma is a per-modality weight vector on the simplex; the search
    always includes uniform weights (== single-alpha). Each subject is fit on its
    own reweighted features, scored on its own val run, averaged across subjects.
    """
    rng = np.random.default_rng(seed)
    n_groups = len(group_sizes)
    gammas = [np.ones(n_groups) / n_groups]  # uniform == single-alpha baseline
    if n_groups > 1:
        gammas += [rng.dirichlet(np.ones(n_groups)) for _ in range(max(n_gamma - 1, 0))]

    scores: dict[str, float] = {}
    best: tuple[float, np.ndarray, float] | None = None
    for gi, gamma in enumerate(gammas):
        # Precompute standardized + gamma-scaled features once per subject.
        prepared = []
        for x_train, y_train, x_val, y_val in splits:
            if standardize_x:
                scaler = Standardizer.fit(x_train)
                x_tr, x_v = scaler.transform(x_train), scaler.transform(x_val)
            else:
                x_tr, x_v = x_train, x_val
            prepared.append((scale_groups(x_tr, group_sizes, gamma), y_train,
                             scale_groups(x_v, group_sizes, gamma), y_val))
        for alpha in alphas:
            fold_scores = []
            for x_tr, y_train, x_v, y_val in prepared:
                pred = fit_predict(x_tr, y_train, x_v, alpha=alpha, fit_intercept=fit_intercept)
                fold_scores.append(float(np.nanmean(vertex_correlations(y_val, pred))))
            mean = float(np.nanmean(fold_scores))
            scores[f"gamma{gi}_alpha{alpha}"] = mean
            if best is None or mean > best[0]:
                best = (mean, gamma, float(alpha))
    assert best is not None
    return best[1], best[2], scores


def banded_fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    group_sizes: list[int],
    run_ids: np.ndarray,
    alphas: list[float],
    n_iter: int = 20,
    n_targets_batch: int = 500,
    max_cv_splits: int = 5,
    random_state: int = 0,
    two_stage: bool = False,
    perc_top_voxels: float = 60.0,
    hg_max_iter: int = 10,
    stage2_cv: int = 5,
    backend_name: str = "numpy",
) -> tuple[np.ndarray, np.ndarray]:
    """Kernelized banded ridge (Yamashita/Nunez-Elizalde), Option A.

    With ``two_stage=True`` this runs yamashita's full recipe: stage 1 random
    search, then stage 2 ``hyper_gradient`` refinement (both are himalaya's only
    two built-in solvers, from the banded-ridge paper) warm-started from stage
    1's deltas and applied to the top ``perc_top_voxels``% of vertices by CV
    score. Stage-1 results are kept for the remaining vertices.

    One linear kernel per feature group; the per-group scalings are chosen by
    random search with a *per-subject run-grouped* inner CV (GroupKFold over
    ``run_ids``), so each subject gets its own per-modality regularization.
    Features are standardized within each group inside the fitted pipeline (fit
    on train, applied to test), so do not pre-standardize ``x_test``.

    Returns (prediction (n_test, V), deltas (n_groups, V) log group scalings).
    """
    from himalaya.backend import set_backend
    from himalaya.kernel_ridge import (
        ColumnKernelizer,
        Kernelizer,
        MultipleKernelRidgeCV,
    )
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    backend = set_backend(backend_name, on_error="warn")

    starts = np.concatenate([[0], np.cumsum(group_sizes)])
    slices = [slice(int(a), int(b)) for a, b in zip(starts[:-1], starts[1:])]
    preprocess = make_pipeline(
        StandardScaler(with_mean=True, with_std=True), Kernelizer(kernel="linear")
    )
    column_kernelizer = ColumnKernelizer(
        [(f"g{i}", preprocess, sl) for i, sl in enumerate(slices)]
    )

    run_ids = np.asarray(run_ids)
    n_runs = len(np.unique(run_ids))
    if n_runs >= 2:
        n_splits = int(min(max_cv_splits, n_runs))
        cv = list(
            GroupKFold(n_splits=n_splits).split(np.zeros(len(run_ids)), groups=run_ids)
        )
    else:  # single training run left after masking -> plain KFold fallback
        cv = 2

    solver_params = dict(
        n_iter=n_iter,
        alphas=np.asarray(alphas, dtype=np.float64),
        n_targets_batch=n_targets_batch,
        n_alphas_batch=5,
        n_targets_batch_refit=n_targets_batch,
        diagonalize_method="svd",  # yamashita's solver_1_params
    )
    model = MultipleKernelRidgeCV(
        kernels="precomputed",
        solver="random_search",
        solver_params=solver_params,
        cv=cv,
        random_state=random_state,
    )
    pipeline = make_pipeline(column_kernelizer, model)
    x_train32 = x_train.astype(np.float32)
    y_train32 = y_train.astype(np.float32)
    x_test32 = x_test.astype(np.float32)

    pipeline.fit(x_train32, y_train32)
    prediction = np.array(
        backend.to_numpy(pipeline.predict(x_test32)), dtype=np.float32, copy=True
    )
    deltas = np.array(backend.to_numpy(model.deltas_), dtype=np.float32, copy=True)

    if two_stage:
        # Select the top-scoring vertices from stage 1 (cv_scores_ is
        # (n_iter, n_targets)), then refine their deltas by gradient descent.
        cv_scores = np.asarray(backend.to_numpy(model.cv_scores_))
        best_cv = cv_scores.max(axis=0)
        threshold = np.percentile(best_cv, 100.0 - perc_top_voxels)
        mask = best_cv > threshold
        if mask.any():
            solver_params_2 = dict(
                max_iter=hg_max_iter,
                hyper_gradient_method="direct",
                max_iter_inner_hyper=10,
                initial_deltas=backend.asarray(
                    np.asarray(backend.to_numpy(model.deltas_))[:, mask]
                ),
            )
            # yamashita does NOT pass cv to stage 2 -> himalaya's default cv=5.
            # Our run-grouped GroupKFold(2) trains each inner fold on a single
            # run, which is far more ill-conditioned and is what made the
            # hyper-gradient diverge. Matching his recipe here.
            # NOTE: a plain 5-fold does not respect run boundaries, so stage 2's
            # refinement sees temporally autocorrelated splits (his code does the
            # same). Stage 1 keeps our run-grouped CV.
            model_2 = MultipleKernelRidgeCV(
                kernels="precomputed",
                solver="hyper_gradient",
                solver_params=solver_params_2,
                cv=stage2_cv,
                random_state=random_state,
            )
            pipeline_2 = make_pipeline(column_kernelizer, model_2)
            pipeline_2.fit(x_train32, y_train32[:, mask])
            prediction[:, mask] = np.asarray(
                backend.to_numpy(pipeline_2.predict(x_test32)), dtype=np.float32
            )
            deltas[:, mask] = np.asarray(
                backend.to_numpy(model_2.deltas_), dtype=np.float32
            )
            print("STAGE2_OK")
    return prediction, deltas
