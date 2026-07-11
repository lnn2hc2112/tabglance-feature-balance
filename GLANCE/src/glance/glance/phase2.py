from typing import Dict, List, Tuple
import time
from datetime import datetime

import pandas as pd
from tqdm.auto import tqdm

from ..base import LocalCounterfactualMethod
from ..utils.action import extract_actions_pandas
from ..utils.centroid import centroid_pandas


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    whole_seconds = int(seconds)
    hours, rem = divmod(whole_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def generate_cluster_centroid_explanations(
    cluster_centroids: Dict[int, pd.DataFrame],
    cf_generator: LocalCounterfactualMethod,
    num_local_counterfactuals: int,
    numerical_features_names: List[str],
    categorical_features_names: List[str],
) -> Tuple[Dict[int, pd.DataFrame], Dict[int, pd.DataFrame], Dict[int, pd.DataFrame]]:
    start_time = time.perf_counter()
    print(
        f"[{_timestamp()}] Generate local counterfactuals start: "
        f"clusters={len(cluster_centroids)}, local_cfs={num_local_counterfactuals}"
    )
    cluster_explanations = {}
    cluster_items = list(cluster_centroids.items())
    for cluster_pos, (i, _centroid) in enumerate(
        tqdm(
            cluster_items,
            desc="GLANCE cluster CF generation",
            unit="cluster",
            dynamic_ncols=True,
        ),
        start=1,
    ):
        if hasattr(cf_generator, "progress_context"):
            cf_generator.progress_context = f"cluster={i} ({cluster_pos}/{len(cluster_items)})"
        cluster_explanations[i] = cf_generator.explain_instances(
            cluster_centroids[i], num_local_counterfactuals
        )
    if hasattr(cf_generator, "progress_context"):
        cf_generator.progress_context = ""
    print(
        f"[{_timestamp()}] Generate local counterfactuals done: "
        f"elapsed={_format_elapsed(time.perf_counter() - start_time)}"
    )
    returned_requested = True
    empty_cfs_idxs = []
    for i, cfs in cluster_explanations.items():
        if cfs.empty:
            empty_cfs_idxs.append(i)
        if cfs.shape[0] != num_local_counterfactuals:
            returned_requested = False
    for i in empty_cfs_idxs:
        del cluster_explanations[i]
    
    if not cluster_explanations:
        raise ValueError("No counterfactuals found for any of the centroids.")
    
    if returned_requested:
        cluster_expl_actions = {
            i: extract_actions_pandas(
                X=pd.concat([cluster_centroids[i]] * num_local_counterfactuals).set_index(
                    cluster_explanations[i].index
                ),
                cfs=cluster_explanations[i],
                categorical_features=categorical_features_names,
                numerical_features=numerical_features_names,
                categorical_no_action_token="-",
            )
            for i, _cfs in cluster_explanations.items()
        }
    else:
        cluster_expl_actions = {
            i: extract_actions_pandas(
                X=pd.concat([cluster_centroids[i]] * cluster_explanations[i].shape[0]).set_index(
                    cluster_explanations[i].index
                ),
                cfs=cluster_explanations[i],
                categorical_features=categorical_features_names,
                numerical_features=numerical_features_names,
                categorical_no_action_token="-",
            )
            for i, _cfs in cluster_explanations.items()
        }

    explanations_centroid = {
        i: centroid_pandas(
            X=cluster_explanations[i],
            numerical_columns=numerical_features_names,
            categorical_columns=categorical_features_names,
        )
        for i, _cfs in cluster_explanations.items()
    }

    return cluster_explanations, cluster_expl_actions, explanations_centroid
