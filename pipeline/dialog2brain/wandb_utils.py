from __future__ import annotations

from typing import Any

from .metrics import fisher_mean


def _wandb_kwargs(config: dict[str, Any], *, family: str, condition: str, fold: int, extra: dict[str, Any] | None) -> dict[str, Any]:
    cfg = config.get("wandb", {}) or {}
    name = f"{family}-{condition}-fold{fold}"
    return {
        "project": cfg.get("project", "dialog2brain"),
        "entity": cfg.get("entity") or None,
        "mode": cfg.get("mode", "online"),
        "name": name,
        "group": condition,
        "tags": [family],
        "config": {"family": family, "condition": condition, "fold": fold, **(extra or {})},
    }


def build_logger(config: dict[str, Any], *, family: str, condition: str, fold: int, extra: dict[str, Any] | None = None) -> Any:
    """WandbLogger for Lightning-trained runs (tribe_finetune, transfer fine-tuning)."""
    kwargs = _wandb_kwargs(config, family=family, condition=condition, fold=fold, extra=extra)
    if kwargs["mode"] == "disabled":  # Arrhenius: wandb not installed; logging only, results-neutral
        return None
    from lightning.pytorch.loggers import WandbLogger

    return WandbLogger(
        project=kwargs["project"],
        entity=kwargs["entity"],
        mode=kwargs["mode"],
        name=kwargs["name"],
        group=kwargs["group"],
        tags=kwargs["tags"],
        config=kwargs["config"],
    )


def _summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    by_key: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if row.get("network") != "all":
            continue
        key = (str(row.get("eval_state")), str(row.get("metric")))
        by_key.setdefault(key, []).append(float(row["value"]))
    return {f"final/{metric}/{state}": fisher_mean(values) for (state, metric), values in by_key.items()}


def log_final_metrics(logger: Any, rows: list[dict[str, Any]]) -> None:
    """Push the held-out summary into a run already opened via build_logger."""
    logger.experiment.log(_summarize(rows))


def log_summary(config: dict[str, Any], *, family: str, condition: str, fold: int, rows: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> None:
    """Standalone W&B run for jobs with no Lightning trainer (linear ridge, zero-shot transfer eval, explainability)."""
    kwargs = _wandb_kwargs(config, family=family, condition=condition, fold=fold, extra=extra)
    if kwargs["mode"] == "disabled":  # Arrhenius: wandb not installed; logging only, results-neutral
        return
    import wandb

    run = wandb.init(
        project=kwargs["project"],
        entity=kwargs["entity"],
        mode=kwargs["mode"],
        name=kwargs["name"],
        group=kwargs["group"],
        tags=kwargs["tags"],
        config=kwargs["config"],
    )
    run.log(_summarize(rows))
    if rows:
        columns = sorted({key for row in rows for key in row})
        # wandb.Table infers one type per column from the data; some columns (e.g. "network",
        # which is "all" for whole-brain rows and an int for per-network rows) mix types across
        # rows, so stringify every cell to keep the table constructible regardless of schema.
        data = [[None if row.get(col) is None else str(row.get(col)) for col in columns] for row in rows]
        table = wandb.Table(columns=columns, data=data)
        run.log({"rows": table})
    run.finish()
