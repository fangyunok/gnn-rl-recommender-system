import json
from pathlib import Path

import pytest

from gnn_rl_recommender.aggregation import METRICS, aggregate


def test_multiseed_aggregation(tmp_path: Path) -> None:
    paths = []
    for seed, recall in [(1, 0.2), (2, 0.4)]:
        payload = {
            "popularity": {name: 0.1 for name in ["recall_at_k", "ndcg_at_k", "coverage_at_k", "diversity_at_k"]},
            "lightgcn": {name: recall for name in ["recall_at_k", "ndcg_at_k", "coverage_at_k", "diversity_at_k"]},
            "policy_weight_sweep": {"0.2": {name: recall for name in ["recall_at_k", "ndcg_at_k", "coverage_at_k", "diversity_at_k"]}},
            "training": {"seed": seed},
        }
        path = tmp_path / f"seed_{seed}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths.append(path)
    result = aggregate(paths, "0.2")
    assert result["seeds"] == [1, 2]
    assert result["summary"]["lightgcn"]["recall_at_k_mean"] == 0.3
    assert result["summary"]["lightgcn"]["recall_at_k_std"] == 0.141421


def _run(tmp_path, seed, baseline=0.4, policy=0.5, **settings):
    data = {
        "training": {"seed": seed},
        "popularity": dict.fromkeys(METRICS, 0.1),
        "lightgcn": dict.fromkeys(METRICS, baseline),
        "policy_weight_sweep": {"0.2": dict.fromkeys(METRICS, policy)},
        **settings,
    }
    path = tmp_path / f"seed_{seed}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_paired_changes_follow_seed_order(tmp_path):
    paths = [_run(tmp_path, 8, 0.2, 0.3), _run(tmp_path, 2, 0.6, 0.5)]
    result = aggregate(paths, "0.2")
    delta = result["policy_minus_lightgcn"]["recall_at_k"]
    assert result["seeds"] == [8, 2]
    assert delta == {"per_seed": [0.1, -0.1], "mean": 0.0, "std": 0.141421}
    json.dumps(result, allow_nan=False)


def test_sample_std_requires_distinct_seeds(tmp_path):
    path = _run(tmp_path, 1)
    for paths in ([], [path], [path, path]):
        with pytest.raises(ValueError, match="seed"):
            aggregate(paths, "0.2")


@pytest.mark.parametrize("field", ["dataset", "split", "top_k", "candidate_k"])
def test_reject_incompatible_experiments(tmp_path, field):
    paths = [_run(tmp_path, 1, **{field: 10}), _run(tmp_path, 2, **{field: 20})]
    with pytest.raises(ValueError, match=field):
        aggregate(paths, "0.2")


def test_reject_inconsistent_user_counts(tmp_path):
    paths = [_run(tmp_path, 1), _run(tmp_path, 2)]
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["popularity"]["evaluated_users"] = 6040
        data["lightgcn"]["evaluated_users"] = 6040
        data["policy_weight_sweep"]["0.2"]["evaluated_users"] = 1000
        path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluated_users"):
        aggregate(paths, "0.2")


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -0.01, 1.01])
def test_reject_impossible_metrics(tmp_path, bad_value):
    with pytest.raises(ValueError, match="recall_at_k"):
        aggregate([_run(tmp_path, 1), _run(tmp_path, 2, policy=bad_value)], "0.2")
