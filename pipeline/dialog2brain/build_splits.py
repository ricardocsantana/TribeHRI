from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .splits import build_default_manifests, write_manifests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deterministic CV split manifests.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    manifests = build_default_manifests(config)
    summary = {
        name: {
            "dataset": manifest["dataset"],
            "n_folds": manifest["n_folds"],
            "n_runs": manifest["n_runs"],
            "split_hash": manifest["split_hash"],
            "test_sizes": [len(fold["test"]) for fold in manifest["folds"]],
        }
        for name, manifest in manifests.items()
    }
    if not args.dry_run:
        summary["written"] = [str(path) for path in write_manifests(config, manifests)]
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
