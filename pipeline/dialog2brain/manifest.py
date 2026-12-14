from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from typing import Any, Iterable

from .config import load_config


def _folds(n_folds: int) -> range:
    return range(int(n_folds))


def _linear_conditions(features: list[str], *, exclusive_groups: list[list[str]]) -> list[dict[str, Any]]:
    groups = [set(group) for group in exclusive_groups]
    rows: list[dict[str, Any]] = []
    for size in range(1, len(features) + 1):
        for combo in itertools.combinations(features, size):
            selected = set(combo)
            if any(len(selected & group) > 1 for group in groups):
                continue
            rows.append({"condition": "+".join(combo), "modalities": list(combo)})
    return rows



def _tribe_condition_by_name(config: dict[str, Any], name: str) -> dict[str, Any]:
    for item in config["tribe"]["finetune_conditions"]:
        if item["name"] == name:
            return dict(item)
    best = config["tribe"].get("best_architecture", {})
    if best.get("name") == name:
        return dict(best)
    raise KeyError(f"Unknown TRIBE condition {name!r}")


def _with_optional_fields(row: dict[str, Any], item: dict[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    out = dict(row)
    for key in keys:
        if key in item and item[key] is not None:
            out[key] = item[key]
    return out

def _rows_for_folds(base: dict[str, Any], folds: Iterable[int], *, seed: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for fold in folds:
        row = {**base, "fold": fold}
        if seed is not None:
            row["seed"] = seed
        rows.append(row)
    return rows


def build_manifest(config: dict[str, Any]) -> list[dict[str, Any]]:
    evaluation = config["evaluation"]
    rows: list[dict[str, Any]] = []

    linear_items = list(config["linear"].get("paper_conditions") or _linear_conditions(
        list(config["linear"]["features"]),
        exclusive_groups=list(config["linear"].get("exclusive_groups", [])),
    ))
    for item in linear_items:
        condition_name = item.get("condition") or item.get("name") or "+".join(item["modalities"])
        rows.extend(
            _rows_for_folds(
                {
                    "family": "linear_ridge",
                    "condition": condition_name,
                    "modalities": list(item["modalities"]),
                    "train_dataset": "dialog2brain",
                    "eval_dataset": "dialog2brain",
                    **evaluation,
                },
                _folds(config["linear"]["folds"]),
            )
        )

    default_seed = int(config["tribe"]["seed"])
    manifest_conditions = list(config["tribe"].get("manifest_conditions") or [
        {"condition": item["name"]} for item in config["tribe"]["finetune_conditions"]
    ])
    for item in manifest_conditions:
        condition_name = item.get("condition") or item["name"]
        condition = _tribe_condition_by_name(config, condition_name)
        seed = int(item.get("seed", default_seed))
        base = _with_optional_fields(
            {
                "family": "tribe_finetune",
                "condition": condition_name,
                "train_dataset": "dialog2brain",
                "eval_dataset": "dialog2brain",
                "architecture": condition,
                **evaluation,
            },
            item,
            # train_dataset/eval_dataset: additive override for manifest_conditions items that
            # target a dataset other than dialog2brain (e.g. TribeHRI's neuroengage_robot /
            # marseille_robot arms). paper.yaml's own manifest_conditions items never set these
            # keys, so this is a no-op there -- every existing row keeps the "dialog2brain"
            # default exactly as before.
            ("run_name", "output_dir", "set", "train_dataset", "eval_dataset"),
        )
        rows.extend(_rows_for_folds(base, _folds(int(item.get("folds", config["tribe"]["folds"]))), seed=seed))

    explainability_jobs = config.get("explainability", {}).get("jobs")
    if explainability_jobs:
        for item in explainability_jobs:
            condition_name = item.get("condition") or config["tribe"]["best_architecture"]["name"]
            condition = _tribe_condition_by_name(config, condition_name)
            base = _with_optional_fields(
                {
                    "family": "tribe_explainability",
                    "condition": condition_name,
                    "method": item["method"],
                    "train_dataset": "dialog2brain",
                    "eval_dataset": item.get("eval_dataset", "dialog2brain"),
                    "architecture": condition,
                    **evaluation,
                },
                item,
                ("eval_state", "transfer_condition", "output_dir", "set", "checkpoint_dir"),
            )
            rows.extend(_rows_for_folds(
                base, _folds(int(item.get("folds", config["tribe"]["folds"]))), seed=default_seed))
    else:
        best = config["tribe"]["best_architecture"]
        for method in config["explainability"]["methods"]:
            conditions = config["tribe"]["finetune_conditions"] if method == "shapley_modality" else [best]
            for condition in conditions:
                rows.extend(
                    _rows_for_folds(
                        {
                            "family": "tribe_explainability",
                            "condition": condition["name"],
                            "method": method,
                            "train_dataset": "dialog2brain",
                            "eval_dataset": "dialog2brain",
                            "architecture": condition,
                            **evaluation,
                        },
                        _folds(config["tribe"]["folds"]),
                        seed=default_seed,
                    )
                )

    for condition in config["transfer"]["conditions"]:
        rows.extend(
            _rows_for_folds(
                {
                    "family": "transfer",
                    "condition": condition["name"],
                    **condition,
                    **evaluation,
                },
                _folds(config["transfer"]["folds"]),
                seed=default_seed,
            )
        )

    return rows

def write_manifest(rows: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".jsonl":
        output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        return
    fieldnames = sorted({key for row in rows for key in row})
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                    for key, value in row.items()
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the dialog2brain paper job manifest.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/job_manifest.csv"))
    parser.add_argument("--family", action="append", default=[], help="Keep only this job family; may be repeated.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--train-dataset", default=None, help="Override train/eval dataset (e.g. dialog2brain_denoised) and route linear_ridge/tribe_finetune outputs to a suffixed dir so baseline results are not clobbered.")
    parser.add_argument("--output-suffix", default=None, help="Output-dir suffix used with --train-dataset (default: the dataset's trailing token, e.g. 'denoised').")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


# Default per-family output roots (mirrors each runner's --output-dir default).
_FAMILY_OUTPUT_ROOT = {"linear_ridge": "outputs/linear_ridge", "tribe_finetune": "outputs/tribe_finetune"}


def main() -> None:
    args = parse_args()
    rows = build_manifest(load_config(args.config, args.set))
    if args.family:
        keep = set(args.family)
        rows = [row for row in rows if row["family"] in keep]
    if args.train_dataset:
        suffix = args.output_suffix or args.train_dataset.replace("dialog2brain_", "") or "denoised"
        for row in rows:
            root = _FAMILY_OUTPUT_ROOT.get(row["family"])
            if root is None:
                raise ValueError(f"--train-dataset only supports {sorted(_FAMILY_OUTPUT_ROOT)}, got family {row['family']!r}")
            row["train_dataset"] = args.train_dataset
            row["eval_dataset"] = args.train_dataset
            row["output_dir"] = f"{root}_{suffix}"
    write_manifest(rows, args.output)
    if args.print_summary:
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["family"]] = counts.get(row["family"], 0) + 1
        print(json.dumps({"output": str(args.output), "n_jobs": len(rows), "families": counts}, indent=2))


if __name__ == "__main__":
    main()
