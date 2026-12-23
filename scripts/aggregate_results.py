"""Aggregate per-model summary JSONs from a `scripts.cluster submit-sweep` run into one CSV.

Each sweep job runs a single model and writes its own results/{model}_summary.json under
{runtime.root}/{experiment}/{model}/results/ (phase_11_*: {runtime.root}/phase_11/{experiment}/; see ml/runtime.py's
experiment_dir). Reading those
back — rather than relying on scripts/train.py's own {experiment}_comparison.csv, which each job
merges its row into but two jobs finishing at once can still race on — is the source of truth.

Usage:
    python -m scripts.aggregate_results --experiment phase_8_efficient_vit --runtime pcad
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ml import expand_path, experiment_dir, load_profile


def aggregate(experiment: str, runtime: str) -> Path:
    runtime_cfg = load_profile(runtime, "runtime")
    root = expand_path(runtime_cfg.get("root"), default="outputs/pcad") or Path("outputs/pcad")
    exp_dir = experiment_dir(root, experiment)
    summary_paths = sorted(exp_dir.glob("*/results/*_summary.json"))
    if not summary_paths:
        raise FileNotFoundError(f"No summary JSONs found under {exp_dir}/*/results/")

    rows = [json.loads(p.read_text()) for p in summary_paths]
    # curated cross-model roll-up belongs in the tracked results/ tree, not in raw outputs/
    output_path = Path("results") / experiment / f"{experiment}_final_comparison.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate per-model sweep summaries into one comparison CSV.")
    parser.add_argument("--experiment", default="large_scale")
    parser.add_argument("--runtime", default="pcad")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_path = aggregate(args.experiment, args.runtime)
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
