from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .evaluation import (
    build_candidate_pool_summary,
    build_comparison_metrics,
    build_feature_type_balance_report,
    build_violation_report,
)
from .io_utils import collect_environment_info, to_jsonable, write_json


def selected_actions_payload(results: Dict[str, Any]) -> Dict[str, Any]:
    return {
        strategy: [
            {
                key: value
                for key, value in record.items()
                if key not in {"action"}
            }
            for record in result["selected_records"]
        ]
        for strategy, result in results.items()
    }


def write_readable_actions(path: Path, results: Dict[str, Any]) -> None:
    lines: List[str] = []
    for strategy, result in results.items():
        lines.append("=" * 80)
        lines.append(f"Strategy: {strategy}")
        lines.append(
            f"Global effectiveness: {result['global_effectiveness']:.2%} "
            f"({result['global_effectiveness_count']})"
        )
        lines.append(f"Mean recourse cost: {result['mean_recourse_cost']:.4f}")
        for record in result["selected_records"]:
            lines.append("")
            lines.append(
                f"Cluster {record['cluster_id']} | size={record['cluster_size']} "
                f"| action_id={record['action_id']} | eff={record['effectiveness']:.2%} "
                f"| cost={record['cost']:.4f} | bias={record.get('feature_type_bias', 0.0):.4f} "
                f"| balance={record.get('feature_type_balance_score', 1.0):.4f} "
                f"| violations={record['violation_count']}"
            )
            lines.append(
                "  feature_type_stats: "
                f"num_sparsity={record.get('numerical_sparsity', 0.0):.4f}, "
                f"cat_sparsity={record.get('categorical_sparsity', 0.0):.4f}, "
                f"relative_eff={record.get('relative_effectiveness', 0.0):.4f}, "
                f"ftb_score={record.get('ftb_score', 0.0):.4f}"
            )
            for feature, change in record.get("changes", {}).items():
                value = change.get("value")
                prefix = "+" if change.get("type") == "numerical" and value > 0 else ""
                arrow = "" if change.get("type") == "numerical" else "→ "
                lines.append(f"  {feature}: {arrow}{prefix}{value}")
            if record.get("violation_features"):
                lines.append(f"  violation_features: {record['violation_features']}")
            if record.get("soft_warnings"):
                lines.append(f"  soft_warnings: {record['soft_warnings']}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def save_outputs(
    output_dir: Path,
    pools: Dict[int, List[Dict[str, Any]]],
    results: Dict[str, Any],
    final_clusters: Dict[int, pd.DataFrame],
    run_config: Dict[str, Any],
    elapsed_time: float | None = None,
    errors_and_warnings: List[str] | None = None,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = build_comparison_metrics(results, elapsed_time=elapsed_time)
    violation_df = build_violation_report(results)
    balance_df = build_feature_type_balance_report(results)
    pool_summary_df = build_candidate_pool_summary(pools)

    paths = {
        "comparison_metrics": output_dir / "comparison_metrics.csv",
        "selected_actions_comparison": output_dir / "selected_actions_comparison.json",
        "selected_actions_readable": output_dir / "selected_actions_readable.txt",
        "actionability_violation_report": output_dir / "actionability_violation_report.csv",
        "feature_type_balance_report": output_dir / "feature_type_balance_report.csv",
        "candidate_pool_summary": output_dir / "candidate_pool_summary.csv",
        "candidate_actions_by_cluster": output_dir / "candidate_actions_by_cluster.json",
        "final_clusters": output_dir / "final_clusters.json",
        "run_config": output_dir / "run_config.json",
        "environment_info": output_dir / "environment_info.txt",
        "errors_and_warnings": output_dir / "errors_and_warnings.txt",
    }

    metrics_df.to_csv(paths["comparison_metrics"], index=False)
    violation_df.to_csv(paths["actionability_violation_report"], index=False)
    balance_df.to_csv(paths["feature_type_balance_report"], index=False)
    pool_summary_df.to_csv(paths["candidate_pool_summary"], index=False)
    write_json(paths["selected_actions_comparison"], selected_actions_payload(results))
    write_readable_actions(paths["selected_actions_readable"], results)
    write_json(paths["candidate_actions_by_cluster"], pools)
    write_json(
        paths["final_clusters"],
        {
            int(cluster_id): {
                "cluster_id": int(cluster_id),
                "cluster_size": int(len(cluster)),
                "row_indices": [int(idx) for idx in cluster.index.tolist()],
            }
            for cluster_id, cluster in final_clusters.items()
        },
    )
    write_json(paths["run_config"], run_config)
    paths["environment_info"].write_text(collect_environment_info(), encoding="utf-8")
    paths["errors_and_warnings"].write_text(
        "\n".join(errors_and_warnings or []) + ("\n" if errors_and_warnings else ""),
        encoding="utf-8",
    )
    return paths


def print_concise_interpretation(metrics_df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("TABGLANCE SELECTION COMPARISON")
    print("=" * 80)
    for _, row in metrics_df.iterrows():
        print(
            f"{row['selection_strategy']}: "
            f"effectiveness={row['global_effectiveness']:.2%}, "
            f"cost={row['mean_recourse_cost']:.4f}, "
            f"feature_type_bias={row['mean_feature_type_bias']:.4f}, "
            f"balance={row['mean_feature_type_balance_score']:.4f}, "
            f"violation_rate={row['actionability_violation_rate']:.2%}, "
            f"invalid_feature_count={int(row['invalid_feature_count'])}, "
            f"invalid_features={row['invalid_features_selected']}"
        )

    if "max-eff" in set(metrics_df["selection_strategy"]):
        baseline = metrics_df[metrics_df["selection_strategy"] == "max-eff"].iloc[0]
        for strategy in metrics_df["selection_strategy"]:
            if strategy == "max-eff":
                continue
            current = metrics_df[metrics_df["selection_strategy"] == strategy].iloc[0]
            print("")
            print(f"Compared with max-eff, {strategy}:")
            print(
                "  violation rate: "
                f"{'decreased' if current['actionability_violation_rate'] < baseline['actionability_violation_rate'] else 'not decreased'}"
            )
            print(
                "  invalid feature count: "
                f"{'decreased' if current['invalid_feature_count'] < baseline['invalid_feature_count'] else 'not decreased'}"
            )
            print(
                "  effectiveness: "
                f"{'decreased' if current['global_effectiveness'] < baseline['global_effectiveness'] else 'increased or stayed similar'}"
            )
            print(
                "  cost: "
                f"{'decreased' if current['mean_recourse_cost'] < baseline['mean_recourse_cost'] else 'increased or stayed similar'}"
            )
            print(
                "  feature-type bias: "
                f"{'decreased' if current['mean_feature_type_bias'] < baseline['mean_feature_type_bias'] else 'not decreased'}"
            )
