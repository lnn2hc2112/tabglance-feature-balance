from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, Tuple

import numpy as np
import pandas as pd

from .actionability import ADULT_FEATURE_ACTIONABILITY, actionability_violation, extract_changed_features

try:
    from glance.utils.action import apply_action_pandas
except Exception:  # pragma: no cover - imports are validated in runtime scripts
    apply_action_pandas = None


def canonicalize_action(
    action: pd.Series,
    numerical_features_names: List[str],
    numerical_feature_ranges: Mapping[str, float] | None = None,
    numerical_change_tolerance_ratio: float = 1e-4,
    numerical_change_absolute_tolerance: float = 1e-6,
) -> pd.Series:
    """Return a copy with numerical reconstruction noise converted to no-op.

    TABCF decodes continuous values and may produce tiny non-zero deltas such as
    ``capital.loss +1e-6``. Counting those as real feature changes inflates
    numerical sparsity and feature-type bias. A feature-scale-relative
    tolerance keeps the decision reproducible across differently scaled
    numerical columns.
    """
    cleaned = action.copy()
    ranges = numerical_feature_ranges or {}
    for feature in numerical_features_names:
        if feature not in cleaned.index:
            continue
        try:
            value = float(cleaned[feature])
        except (TypeError, ValueError):
            continue
        feature_range = abs(float(ranges.get(feature, 0.0)))
        threshold = max(
            float(numerical_change_absolute_tolerance),
            feature_range * float(numerical_change_tolerance_ratio),
        )
        if abs(value) < threshold:
            cleaned[feature] = 0.0
    return cleaned


def feature_type_statistics(
    action: pd.Series,
    numerical_features_names: List[str],
    categorical_features_names: List[str],
    categorical_no_action_token: str = "-",
) -> Dict[str, float | int]:
    """Measure normalized numerical/categorical utilization for one action.

    The two sparsity values are normalized by the available features of each
    type, so a dataset with 4 numerical and 8 categorical columns is not judged
    by raw counts alone. Lower ``feature_type_bias`` is better.
    """
    numerical_changed = 0
    for feature in numerical_features_names:
        if feature not in action.index:
            continue
        try:
            numerical_changed += int(float(action[feature]) != 0.0)
        except (TypeError, ValueError):
            numerical_changed += int(action[feature] != categorical_no_action_token)

    categorical_changed = sum(
        1
        for feature in categorical_features_names
        if feature in action.index and action[feature] != categorical_no_action_token
    )
    numerical_sparsity = (
        numerical_changed / len(numerical_features_names)
        if numerical_features_names
        else 0.0
    )
    categorical_sparsity = (
        categorical_changed / len(categorical_features_names)
        if categorical_features_names
        else 0.0
    )
    feature_type_bias = abs(numerical_sparsity - categorical_sparsity)
    return {
        "numerical_changed_count": numerical_changed,
        "categorical_changed_count": categorical_changed,
        "numerical_sparsity": float(numerical_sparsity),
        "categorical_sparsity": float(categorical_sparsity),
        "feature_type_bias": float(feature_type_bias),
        "feature_type_balance_score": float(1.0 - feature_type_bias),
    }


def normalize_costs(costs: Iterable[float]) -> List[float]:
    values = np.asarray(list(costs), dtype=float)
    finite_mask = np.isfinite(values)
    if not finite_mask.any():
        return [0.0 for _ in values]
    finite = values[finite_mask]
    min_cost = finite.min()
    max_cost = finite.max()
    if abs(max_cost - min_cost) < 1e-12:
        return [0.0 for _ in values]
    normalized = []
    for value in values:
        if np.isfinite(value):
            normalized.append(float((value - min_cost) / (max_cost - min_cost)))
        else:
            normalized.append(1.0)
    return normalized


def evaluate_action_on_cluster(
    model: Any,
    cluster: pd.DataFrame,
    action: pd.Series,
    dist_func_dataframe: Callable[[pd.DataFrame, pd.DataFrame], pd.Series],
    numerical_features_names: List[str],
    categorical_features_names: List[str],
) -> Dict[str, Any]:
    if apply_action_pandas is None:
        raise ImportError("glance.utils.action.apply_action_pandas is unavailable.")

    cfs = apply_action_pandas(
        X=cluster,
        action=action,
        numerical_columns=numerical_features_names,
        categorical_columns=categorical_features_names,
        categorical_no_action_token="-",
    )
    predictions = model.predict(cfs)
    n_flipped = int(np.asarray(predictions).sum())
    if n_flipped > 0:
        factuals_flipped = cluster[predictions == 1]
        cfs_flipped = cfs[predictions == 1]
        recourse_cost_sum = float(dist_func_dataframe(factuals_flipped, cfs_flipped).sum())
        mean_cost = recourse_cost_sum / n_flipped
    else:
        recourse_cost_sum = 0.0
        mean_cost = float("inf")
    return {
        "n_flipped": n_flipped,
        "effectiveness": n_flipped / len(cluster) if len(cluster) else 0.0,
        "recourse_cost_sum": recourse_cost_sum,
        "cost": mean_cost,
    }


def evaluate_candidate_pool(
    model: Any,
    cluster_id: int,
    cluster: pd.DataFrame,
    candidate_actions: pd.DataFrame,
    dist_func_dataframe: Callable[[pd.DataFrame, pd.DataFrame], pd.Series],
    numerical_features_names: List[str],
    categorical_features_names: List[str],
    alpha: float = 1.0,
    beta: float = 0.2,
    gamma: float = 0.5,
    effectiveness_weight: float = 1.0,
    cost_weight: float = 0.2,
    balance_weight: float = 0.5,
    constraint_weight: float = 0.1,
    relative_effectiveness_threshold: float = 0.9,
    numerical_feature_ranges: Mapping[str, float] | None = None,
    numerical_change_tolerance_ratio: float = 1e-4,
    numerical_change_absolute_tolerance: float = 1e-6,
    feature_actionability: Dict[str, List[str]] = ADULT_FEATURE_ACTIONABILITY,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for action_pos, (_row_idx, action) in enumerate(candidate_actions.iterrows()):
        action = canonicalize_action(
            action,
            numerical_features_names=numerical_features_names,
            numerical_feature_ranges=numerical_feature_ranges,
            numerical_change_tolerance_ratio=numerical_change_tolerance_ratio,
            numerical_change_absolute_tolerance=numerical_change_absolute_tolerance,
        )
        eval_stats = evaluate_action_on_cluster(
            model=model,
            cluster=cluster,
            action=action,
            dist_func_dataframe=dist_func_dataframe,
            numerical_features_names=numerical_features_names,
            categorical_features_names=categorical_features_names,
        )
        violation = actionability_violation(action, feature_actionability)
        changed = extract_changed_features(
            action,
            tolerance=numerical_change_absolute_tolerance,
        )
        type_stats = feature_type_statistics(
            action,
            numerical_features_names=numerical_features_names,
            categorical_features_names=categorical_features_names,
        )
        rows.append({
            "cluster_id": int(cluster_id),
            "cluster_size": int(len(cluster)),
            "action_id": int(action_pos),
            "action": action,
            "selected_action": action.to_dict(),
            "changed_features": changed["changed_features"],
            "changes": changed["changes"],
            "n_flipped": eval_stats["n_flipped"],
            "effectiveness": eval_stats["effectiveness"],
            "recourse_cost_sum": eval_stats["recourse_cost_sum"],
            "cost": eval_stats["cost"],
            **type_stats,
            **violation,
        })
    normalized_costs = normalize_costs([row["cost"] for row in rows])
    max_effectiveness = max((row["effectiveness"] for row in rows), default=0.0)
    max_violation_count = max((row["violation_count"] for row in rows), default=0)
    for row, norm_cost in zip(rows, normalized_costs):
        normalized_violation = (
            row["violation_count"] / max_violation_count
            if max_violation_count > 0
            else 0.0
        )
        relative_effectiveness = (
            row["effectiveness"] / max_effectiveness
            if max_effectiveness > 0
            else 0.0
        )
        row["normalized_cost"] = norm_cost
        row["normalized_violation_count"] = float(normalized_violation)
        row["relative_effectiveness"] = float(relative_effectiveness)
        row["ftb_eligible"] = bool(
            max_effectiveness > 0
            and relative_effectiveness >= relative_effectiveness_threshold
        )
        row["score"] = (
            alpha * row["effectiveness"]
            - beta * norm_cost
            - gamma * row["violation_count"]
        )
        row["ftb_score"] = (
            effectiveness_weight * row["effectiveness"]
            - cost_weight * norm_cost
            - balance_weight * row["feature_type_bias"]
            - constraint_weight * normalized_violation
        )
    return rows


def build_candidate_pools(
    model: Any,
    clusters: Dict[int, pd.DataFrame],
    cluster_expl_actions: Dict[int, pd.DataFrame],
    dist_func_dataframe: Callable[[pd.DataFrame, pd.DataFrame], pd.Series],
    numerical_features_names: List[str],
    categorical_features_names: List[str],
    alpha: float = 1.0,
    beta: float = 0.2,
    gamma: float = 0.5,
    effectiveness_weight: float = 1.0,
    cost_weight: float = 0.2,
    balance_weight: float = 0.5,
    constraint_weight: float = 0.1,
    relative_effectiveness_threshold: float = 0.9,
    numerical_feature_ranges: Mapping[str, float] | None = None,
    numerical_change_tolerance_ratio: float = 1e-4,
    numerical_change_absolute_tolerance: float = 1e-6,
) -> Dict[int, List[Dict[str, Any]]]:
    pools = {}
    for cluster_id, cluster in clusters.items():
        pools[int(cluster_id)] = evaluate_candidate_pool(
            model=model,
            cluster_id=int(cluster_id),
            cluster=cluster,
            candidate_actions=cluster_expl_actions[cluster_id],
            dist_func_dataframe=dist_func_dataframe,
            numerical_features_names=numerical_features_names,
            categorical_features_names=categorical_features_names,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            effectiveness_weight=effectiveness_weight,
            cost_weight=cost_weight,
            balance_weight=balance_weight,
            constraint_weight=constraint_weight,
            relative_effectiveness_threshold=relative_effectiveness_threshold,
            numerical_feature_ranges=numerical_feature_ranges,
            numerical_change_tolerance_ratio=numerical_change_tolerance_ratio,
            numerical_change_absolute_tolerance=numerical_change_absolute_tolerance,
        )
    return pools


def _select_max_eff(pool: List[Dict[str, Any]]) -> Dict[str, Any]:
    return max(pool, key=lambda r: (r["n_flipped"], -r["recourse_cost_sum"]))


def _select_actionable_cost_aware(pool: List[Dict[str, Any]]) -> Dict[str, Any]:
    return max(pool, key=lambda r: (r["score"], -r["violation_count"], r["effectiveness"], -r["cost"]))


def _select_filter_cost_threshold(pool: List[Dict[str, Any]], tau: float) -> Dict[str, Any]:
    valid = [row for row in pool if row["violation_count"] == 0]
    valid_above_tau = [row for row in valid if row["effectiveness"] >= tau]
    if valid_above_tau:
        return min(valid_above_tau, key=lambda r: (r["cost"], -r["effectiveness"]))
    return min(pool, key=lambda r: (r["violation_count"], -r["effectiveness"], r["cost"]))


def _select_feature_type_bias_aware(pool: List[Dict[str, Any]]) -> Dict[str, Any]:
    eligible = [row for row in pool if row.get("ftb_eligible", False)]
    search_pool = eligible if eligible else pool
    selected = max(
        search_pool,
        key=lambda r: (
            r.get("ftb_score", float("-inf")),
            -r.get("feature_type_bias", 1.0),
            r.get("effectiveness", 0.0),
            -r.get("cost", float("inf")),
        ),
    )
    result = dict(selected)
    result["ftb_gate_fallback"] = not bool(eligible)
    result["ftb_eligible_candidate_count"] = len(eligible)
    return result


def select_from_pool(strategy: str, pool: List[Dict[str, Any]], tau: float = 0.95) -> Dict[str, Any]:
    if not pool:
        raise ValueError("candidate pool is empty")
    if strategy in {"max-eff", "TabGLANCE-max-eff"}:
        selected = _select_max_eff(pool)
    elif strategy in {"actionable-cost-aware", "Actionable-TabGLANCE-score"}:
        selected = _select_actionable_cost_aware(pool)
    elif strategy in {"actionable-filter-cost-threshold", "Actionable-TabGLANCE-filter"}:
        selected = _select_filter_cost_threshold(pool, tau=tau)
    elif strategy in {
        "feature-type-bias-aware",
        "ftb-tabglance",
        "Feature-Type-Bias-Aware-TabGLANCE",
    }:
        selected = _select_feature_type_bias_aware(pool)
    else:
        raise ValueError(f"Unsupported selection strategy: {strategy}")
    return dict(selected)


def compare_selection_strategies(
    model: Any,
    instances: pd.DataFrame,
    clusters: Dict[int, pd.DataFrame],
    cluster_expl_actions: Dict[int, pd.DataFrame],
    dist_func_dataframe: Callable[[pd.DataFrame, pd.DataFrame], pd.Series],
    numerical_features_names: List[str],
    categorical_features_names: List[str],
    strategies: List[str],
    alpha: float = 1.0,
    beta: float = 0.2,
    gamma: float = 0.5,
    tau: float = 0.95,
    effectiveness_weight: float = 1.0,
    cost_weight: float = 0.2,
    balance_weight: float = 0.5,
    constraint_weight: float = 0.1,
    relative_effectiveness_threshold: float = 0.9,
    numerical_feature_ranges: Mapping[str, float] | None = None,
    numerical_change_tolerance_ratio: float = 1e-4,
    numerical_change_absolute_tolerance: float = 1e-6,
) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[str, Any]]:
    pools = build_candidate_pools(
        model=model,
        clusters=clusters,
        cluster_expl_actions=cluster_expl_actions,
        dist_func_dataframe=dist_func_dataframe,
        numerical_features_names=numerical_features_names,
        categorical_features_names=categorical_features_names,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        effectiveness_weight=effectiveness_weight,
        cost_weight=cost_weight,
        balance_weight=balance_weight,
        constraint_weight=constraint_weight,
        relative_effectiveness_threshold=relative_effectiveness_threshold,
        numerical_feature_ranges=numerical_feature_ranges,
        numerical_change_tolerance_ratio=numerical_change_tolerance_ratio,
        numerical_change_absolute_tolerance=numerical_change_absolute_tolerance,
    )

    results: Dict[str, Any] = {}
    for strategy in strategies:
        selected_records = []
        selected_actions = []
        for cluster_id, pool in pools.items():
            selected = select_from_pool(strategy, pool, tau=tau)
            selected["selection_strategy"] = strategy
            method_names = {
                "max-eff": "TabGLANCE-max-eff",
                "actionable-cost-aware": "Actionable-TabGLANCE-score",
                "actionable-filter-cost-threshold": "Actionable-TabGLANCE-filter",
                "feature-type-bias-aware": "FTB-TabGLANCE",
                "ftb-tabglance": "FTB-TabGLANCE",
                "Feature-Type-Bias-Aware-TabGLANCE": "FTB-TabGLANCE",
            }
            selected["method_name"] = method_names.get(strategy, strategy)
            selected_records.append(selected)
            selected_actions.append(selected["action"])

        from glance.glance.glance import cumulative

        global_eff, global_cost, chosen_actions, final_costs = cumulative(
            model,
            instances,
            selected_actions,
            dist_func_dataframe,
            numerical_features_names,
            categorical_features_names,
            "-",
        )
        mean_cost = global_cost / global_eff if global_eff else float("inf")
        results[strategy] = {
            "selected_records": selected_records,
            "global_effectiveness_count": int(global_eff),
            "global_effectiveness": global_eff / len(instances) if len(instances) else 0.0,
            "global_cost_sum": float(global_cost),
            "mean_recourse_cost": float(mean_cost),
            "chosen_actions": chosen_actions.tolist() if hasattr(chosen_actions, "tolist") else chosen_actions,
            "final_costs": final_costs.tolist() if hasattr(final_costs, "tolist") else final_costs,
        }
    return pools, results
