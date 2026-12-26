from __future__ import annotations

import json
from pathlib import Path

import numpy as np

METRICS = ("recall_at_k", "ndcg_at_k", "coverage_at_k", "diversity_at_k")


def aggregate(paths: list[Path], policy_weight: str) -> dict:
    """Compare matched training runs. Paired deltas follow the returned seed order."""
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    seeds = [run["training"]["seed"] for run in runs]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Sample standard deviation requires at least two distinct seeds, one run each")
    for field in ("dataset", "split", "top_k", "candidate_k"):
        if any(run.get(field) != runs[0].get(field) for run in runs[1:]):
            raise ValueError(f"Inconsistent {field} across runs")

    methods = {
        "popularity": [run["popularity"] for run in runs],
        "lightgcn": [run["lightgcn"] for run in runs],
        "lightgcn_plus_policy": [run["policy_weight_sweep"][policy_weight] for run in runs],
    }
    user_count = methods["popularity"][0].get("evaluated_users")
    if user_count is not None and user_count <= 0:
        raise ValueError("evaluated_users must be positive")
    for method, values in methods.items():
        if any(value.get("evaluated_users") != user_count for value in values):
            raise ValueError(f"Inconsistent evaluated_users for {method}")

    summary: dict[str, dict[str, float]] = {method: {} for method in methods}
    paired = {}
    for metric in METRICS:
        scores = {
            method: np.array([row[metric] for row in values], dtype=float)
            for method, values in methods.items()
        }
        for method, samples in scores.items():
            if not np.all((0 <= samples) & (samples <= 1)):
                raise ValueError(f"Expected finite {method}.{metric} values in [0, 1]")
            summary[method][f"{metric}_mean"] = round(float(samples.mean()), 6)
            summary[method][f"{metric}_std"] = round(float(samples.std(ddof=1)), 6)

        # Compare both rankers on the same seed before estimating the spread.
        delta = scores["lightgcn_plus_policy"] - scores["lightgcn"]
        paired[metric] = {
            "per_seed": delta.round(6).tolist(),
            "mean": round(float(delta.mean()), 6),
            "std": round(float(delta.std(ddof=1)), 6),
        }
    return {
        "seeds": seeds,
        "number_of_runs": len(runs),
        "policy_weight": float(policy_weight),
        "summary": summary,
        "policy_minus_lightgcn": paired,
        "source_files": [str(path) for path in paths],
    }

