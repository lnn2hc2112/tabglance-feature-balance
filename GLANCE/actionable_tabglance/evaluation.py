from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import pandas as pd


def feature_type_utilization(selected_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    numerical_only = 0
    categorical_only = 0
    mixed = 0
    numerical_change_count = 0
    categorical_change_count = 0
    feature_counter = Counter()

    for record in selected_records:
        changes = record.get("changes", {})
        num = sum(1 for change in changes.values() if change.get("type") == "numerical")
        cat = sum(1 for change in changes.values() if change.get("type") == "categorical")
        numerical_change_count += num
        categorical_change_count += cat
        for feature in record.get("changed_features", []):
            feature_counter[feature] += 1
        if num > 0 and cat > 0:
            mixed += 1
        elif num > 0:
            numerical_only += 1
        elif cat > 0:
            categorical_only += 1

    return {
        "numerical_only_actions": numerical_only,
        "categorical_only_actions": categorical_only,
        "mixed_actions": mixed,
        "numerical_change_count": numerical_change_count,
        "categorical_change_count": categorical_change_count,
        "mixed_action_count": mixed,
        "feature_type_utilization": dict(feature_counter),
    }


def strategy_metrics(
    strategy: str,
    result: Dict[str, Any],
    elapsed_time: float | None = None,
) -> Dict[str, Any]:
    selected_records = result["selected_records"]
    explanation_size = len(selected_records)
    actions_with_violations = [
        record for record in selected_records if record.get("violation_count", 0) > 0
    ]
    invalid_features = sorted({
        feature
        for record in selected_records
        for feature in record.get("violation_features", [])
    })
    invalid_feature_count = sum(record.get("violation_count", 0) for record in selected_records)
    util = feature_type_utilization(selected_records)
    mean_feature_type_bias = (
        sum(record.get("feature_type_bias", 0.0) for record in selected_records)
        / explanation_size
        if explanation_size
        else 0.0
    )
    mean_numerical_sparsity = (
        sum(record.get("numerical_sparsity", 0.0) for record in selected_records)
        / explanation_size
        if explanation_size
        else 0.0
    )
    mean_categorical_sparsity = (
        sum(record.get("categorical_sparsity", 0.0) for record in selected_records)
        / explanation_size
        if explanation_size
        else 0.0
    )

    return {
        "selection_strategy": strategy,
        "method_name": selected_records[0].get("method_name") if selected_records else strategy,
        "global_effectiveness": result["global_effectiveness"],
        "global_effectiveness_count": result["global_effectiveness_count"],
        "mean_recourse_cost": result["mean_recourse_cost"],
        "explanation_size": explanation_size,
        "actionability_violation_rate": (
            len(actions_with_violations) / explanation_size if explanation_size else 0.0
        ),
        "invalid_feature_count": invalid_feature_count,
        "invalid_features_selected": ",".join(invalid_features),
        "average_violation_count_per_action": (
            invalid_feature_count / explanation_size if explanation_size else 0.0
        ),
        "mean_feature_type_bias": mean_feature_type_bias,
        "mean_feature_type_balance_score": 1.0 - mean_feature_type_bias,
        "mean_numerical_sparsity": mean_numerical_sparsity,
        "mean_categorical_sparsity": mean_categorical_sparsity,
        "ftb_gate_fallback_count": sum(
            int(record.get("ftb_gate_fallback", False)) for record in selected_records
        ),
        "numerical_change_count": util["numerical_change_count"],
        "categorical_change_count": util["categorical_change_count"],
        "mixed_action_count": util["mixed_action_count"],
        "numerical_only_actions": util["numerical_only_actions"],
        "categorical_only_actions": util["categorical_only_actions"],
        "mixed_actions": util["mixed_actions"],
        "feature_type_utilization": util["feature_type_utilization"],
        "elapsed_time": elapsed_time,
    }


def build_comparison_metrics(results: Dict[str, Any], elapsed_time: float | None = None) -> pd.DataFrame:
    return pd.DataFrame([
        strategy_metrics(strategy, result, elapsed_time=elapsed_time)
        for strategy, result in results.items()
    ])


def build_violation_report(results: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for strategy, result in results.items():
        for record in result["selected_records"]:
            rows.append({
                "selection_strategy": strategy,
                "method_name": record.get("method_name"),
                "cluster_id": record.get("cluster_id"),
                "cluster_size": record.get("cluster_size"),
                "action_id": record.get("action_id"),
                "violation_count": record.get("violation_count"),
                "violation_features": ",".join(record.get("violation_features", [])),
                "changed_features": ",".join(record.get("changed_features", [])),
                "semi_actionable_features": ",".join(record.get("semi_actionable_features", [])),
                "weakly_actionable_features": ",".join(record.get("weakly_actionable_features", [])),
                "actionable_features": ",".join(record.get("actionable_features", [])),
                "soft_warnings": " | ".join(record.get("soft_warnings", [])),
                "effectiveness": record.get("effectiveness"),
                "cost": record.get("cost"),
                "score": record.get("score"),
                "ftb_score": record.get("ftb_score"),
                "relative_effectiveness": record.get("relative_effectiveness"),
                "ftb_eligible": record.get("ftb_eligible"),
                "feature_type_bias": record.get("feature_type_bias"),
                "feature_type_balance_score": record.get("feature_type_balance_score"),
                "numerical_sparsity": record.get("numerical_sparsity"),
                "categorical_sparsity": record.get("categorical_sparsity"),
            })
    return pd.DataFrame(rows)


def build_feature_type_balance_report(results: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for strategy, result in results.items():
        for record in result["selected_records"]:
            rows.append({
                "selection_strategy": strategy,
                "method_name": record.get("method_name"),
                "cluster_id": record.get("cluster_id"),
                "cluster_size": record.get("cluster_size"),
                "action_id": record.get("action_id"),
                "effectiveness": record.get("effectiveness"),
                "relative_effectiveness": record.get("relative_effectiveness"),
                "cost": record.get("cost"),
                "numerical_changed_count": record.get("numerical_changed_count"),
                "categorical_changed_count": record.get("categorical_changed_count"),
                "numerical_sparsity": record.get("numerical_sparsity"),
                "categorical_sparsity": record.get("categorical_sparsity"),
                "feature_type_bias": record.get("feature_type_bias"),
                "feature_type_balance_score": record.get("feature_type_balance_score"),
                "violation_count": record.get("violation_count"),
                "ftb_score": record.get("ftb_score"),
                "ftb_eligible": record.get("ftb_eligible"),
                "ftb_gate_fallback": record.get("ftb_gate_fallback", False),
            })
    return pd.DataFrame(rows)


def build_candidate_pool_summary(pools: Dict[int, List[Dict[str, Any]]]) -> pd.DataFrame:
    rows = []
    for cluster_id, pool in pools.items():
        rows.append({
            "cluster_id": cluster_id,
            "candidate_count": len(pool),
            "valid_candidate_count": sum(1 for row in pool if row["violation_count"] == 0),
            "min_violation_count": min((row["violation_count"] for row in pool), default=None),
            "max_effectiveness": max((row["effectiveness"] for row in pool), default=None),
            "min_cost": min((row["cost"] for row in pool), default=None),
            "ftb_eligible_candidate_count": sum(
                1 for row in pool if row.get("ftb_eligible", False)
            ),
            "min_feature_type_bias": min(
                (row.get("feature_type_bias", 1.0) for row in pool),
                default=None,
            ),
            "min_eligible_feature_type_bias": min(
                (
                    row.get("feature_type_bias", 1.0)
                    for row in pool
                    if row.get("ftb_eligible", False)
                ),
                default=None,
            ),
            "hard_violation_features": ",".join(sorted({
                feature
                for row in pool
                for feature in row.get("violation_features", [])
            })),
        })
    return pd.DataFrame(rows)
