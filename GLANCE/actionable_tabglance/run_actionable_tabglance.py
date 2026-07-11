from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from .evaluation import build_comparison_metrics
from .reporting import print_concise_interpretation, save_outputs
from .selection import compare_selection_strategies


def _make_one_hot_encoder(**kwargs) -> OneHotEncoder:
    try:
        return OneHotEncoder(sparse_output=False, **kwargs)
    except TypeError:
        return OneHotEncoder(sparse=False, **kwargs)


def _format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    whole = int(seconds)
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    return f"{minutes}m {secs}s"


def _setup_paths() -> Dict[str, Path]:
    package_dir = Path(__file__).resolve().parent
    glance_root = package_dir.parent
    repo_root = glance_root.parent
    tabcf_root = repo_root / "TABCF"
    glance_src = glance_root / "src"
    for path in [glance_src, tabcf_root, repo_root]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return {
        "glance_root": glance_root,
        "repo_root": repo_root,
        "tabcf_root": tabcf_root,
        "glance_src": glance_src,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run baseline, Actionable, or Feature-Type Bias-Aware TabGLANCE on Adult."
    )
    parser.add_argument("--mode", choices=["full-run", "post-hoc"], default="full-run")
    parser.add_argument("--selected-actions-json", default=None)
    parser.add_argument("--candidate-pools-json", default=None)
    parser.add_argument("--dataset", default="adult")
    parser.add_argument(
        "--model",
        default="tabcf-mlp",
        choices=["tabcf-mlp", "xgb"],
        help="Use tabcf-mlp for accurate reporting; xgb is a legacy CLI alias.",
    )
    parser.add_argument("--candidate-generator", default="tabcf")
    parser.add_argument("--initial-clusters", type=int, default=100)
    parser.add_argument("--final-clusters", type=int, default=4)
    parser.add_argument("--n-local-cfs", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=250)
    parser.add_argument("--latent-weight", type=float, default=0.5)
    parser.add_argument(
        "--latent-jitter-std",
        type=float,
        default=0.0,
        help=(
            "Seeded Gaussian jitter for TABCF latent restarts after the first CF. "
            "Use a small value such as 0.05 to diversify candidate pools."
        ),
    )
    parser.add_argument(
        "--selection-strategies",
        nargs="+",
        default=["max-eff", "actionable-cost-aware", "actionable-filter-cost-threshold"],
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=0.95)
    parser.add_argument("--effectiveness-weight", type=float, default=1.0)
    parser.add_argument("--cost-weight", type=float, default=0.2)
    parser.add_argument("--balance-weight", type=float, default=0.5)
    parser.add_argument("--constraint-weight", type=float, default=0.1)
    parser.add_argument(
        "--relative-effectiveness-threshold",
        type=float,
        default=0.9,
        help=(
            "FTB gate relative to the best candidate in each cluster. "
            "0.9 keeps candidates with at least 90%% of cluster-best effectiveness."
        ),
    )
    parser.add_argument(
        "--numerical-change-tolerance-ratio",
        type=float,
        default=1e-4,
        help="Ignore numerical deltas smaller than this fraction of the training feature range.",
    )
    parser.add_argument(
        "--numerical-change-absolute-tolerance",
        type=float,
        default=1e-6,
        help="Absolute floor for numerical no-change detection.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional exact output-folder name; useful for matching a tee log to one run.",
    )
    parser.add_argument("--save-candidate-pools", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    return parser.parse_args()


def _resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return device_arg


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_full(args: argparse.Namespace) -> Path:
    if not 0.0 <= args.relative_effectiveness_threshold <= 1.0:
        raise ValueError("--relative-effectiveness-threshold must be between 0 and 1.")
    if args.latent_jitter_std < 0.0:
        raise ValueError("--latent-jitter-std must be non-negative.")
    if args.numerical_change_tolerance_ratio < 0.0:
        raise ValueError("--numerical-change-tolerance-ratio must be non-negative.")
    for name in (
        "effectiveness_weight",
        "cost_weight",
        "balance_weight",
        "constraint_weight",
    ):
        if getattr(args, name) < 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative.")

    paths = _setup_paths()
    glance_root = paths["glance_root"]
    tabcf_root = paths["tabcf_root"]
    output_base = Path(args.output_dir)
    if not output_base.is_absolute():
        output_base = glance_root / output_base
    output_base.mkdir(parents=True, exist_ok=True)
    uses_ftb = any(
        strategy in {
            "feature-type-bias-aware",
            "ftb-tabglance",
            "Feature-Type-Bias-Aware-TabGLANCE",
        }
        for strategy in args.selection_strategies
    )
    output_prefix = "ftb_tabglance" if uses_ftb else "actionable_tabglance"
    if args.run_name:
        if Path(args.run_name).name != args.run_name:
            raise ValueError("--run-name must be a single folder name, not a path.")
        output_name = args.run_name
    else:
        output_name = f"{output_prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
    output_dir = output_base / output_name
    output_dir.mkdir(parents=True, exist_ok=False)

    if args.dataset != "adult":
        raise ValueError("This runner currently supports --dataset adult only.")
    if args.candidate_generator != "tabcf":
        raise ValueError("This runner currently supports --candidate-generator tabcf only.")
    if args.model == "xgb":
        print(
            "WARNING: --model xgb is a legacy alias; this Adult runner actually "
            "loads the pretrained TABCF MLP. Recording model_resolved=tabcf-mlp."
        )

    _set_seed(args.seed)
    device = _resolve_device(args.device)

    from glance.glance.glance import GLANCE
    from glance.local_cfs.tabcf_method import TabCFMethod
    from tabcf.latent_utils import recover_data, split_num_cat_target  # noqa: F401 - import validates TABCF path
    from tabcf.vae.model import BBMLPCLF, Decoder_model, Encoder_model_Z
    from utils_train import preprocess

    old_cwd = Path.cwd()
    os.chdir(tabcf_root)
    start_time = time.perf_counter()
    warnings: List[str] = []
    try:
        dataname = "adult"
        data_dir = Path("data") / dataname
        vae_ckpt_dir = (
            Path("tabcf/vae/ckpt")
            / dataname
            / "num_encoding[min_max_torch]_num_loss[L2]_cat_actv[gumbel_softmax, tau=1.0]_cont_actv[sigmoid]_reparam"
        )
        bb_model_path = data_dir / "black_box_mlp_hidden_16.pkl"
        token_dim = 4

        with (data_dir / "info.json").open() as f:
            info = json.load(f)

        num_cols = [info["column_names"][i] for i in info["num_col_idx"]]
        cat_cols = [info["column_names"][i] for i in info["cat_col_idx"]]
        target_col = info["target_col"]
        target_cls = info["target_class"]

        train_df = pd.read_csv(data_dir / "train.csv")
        test_df = pd.read_csv(data_dir / "test.csv")
        for col in cat_cols + [target_col]:
            train_df[col] = train_df[col].str.strip()
            test_df[col] = test_df[col].str.strip()

        train_df["target"] = (train_df[target_col] == target_cls).astype(int)
        test_df["target"] = (test_df[target_col] == target_cls).astype(int)
        train_df = train_df.drop(columns=[target_col])
        test_df = test_df.drop(columns=[target_col])
        print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
        numerical_feature_ranges = {
            col: float(train_df[col].max() - train_df[col].min())
            for col in num_cols
        }

        ohe_transformer = ColumnTransformer([
            ("num", MinMaxScaler(), num_cols),
            ("cat", _make_one_hot_encoder(handle_unknown="ignore"), cat_cols),
        ])
        ohe_transformer.fit(train_df[num_cols + cat_cols])
        x_train_ohe = ohe_transformer.transform(train_df[num_cols + cat_cols])

        cont_feature_indexes = list(range(len(num_cols)))
        cat_feature_indexes = []
        offset = len(num_cols)
        for cats in ohe_transformer.named_transformers_["cat"].categories_:
            n_cats = len(cats)
            cat_feature_indexes.append(list(range(offset, offset + n_cats)))
            offset += n_cats

        _, _, categories, d_numerical, num_inverse, cat_inverse, _ = preprocess(
            str(data_dir), task_type=info["task_type"], inverse=True, num_encoding="min_max_torch"
        )

        pre_decoder = Decoder_model(
            2, d_numerical, categories, token_dim,
            n_head=1, factor=32, gumbel_softmax=True, sigmoid=True, tau=1.0
        ).to(device)
        pre_decoder.load_state_dict(torch.load(vae_ckpt_dir / "decoder.pt", map_location=device))
        pre_decoder.eval()

        pre_encoder = Encoder_model_Z(2, d_numerical, categories, token_dim, n_head=1, factor=32).to(device)
        pre_encoder.load_state_dict(torch.load(vae_ckpt_dir / "encoder.pt", map_location=device))
        pre_encoder.eval()

        black_box_clf = BBMLPCLF(x_train_ohe.shape[1]).to(device)
        black_box_clf.load_state_dict(torch.load(bb_model_path, map_location=device))
        black_box_clf.eval()

        info["pre_decoder"] = pre_decoder
        info["token_dim"] = token_dim

        tabcf = TabCFMethod()
        tabcf.fit(
            pre_encoder=pre_encoder,
            pre_decoder=pre_decoder,
            black_box_clf=black_box_clf,
            token_dim=token_dim,
            num_inverse=num_inverse,
            cat_inverse=cat_inverse,
            info=info,
            ohe_transformer=ohe_transformer,
            input_encoded_continuous_feature_indexes=cont_feature_indexes,
            input_encoded_categorical_feature_indexes=cat_feature_indexes,
            num_cols=num_cols,
            cat_cols=cat_cols,
            device=device,
            max_iter=args.max_iter,
            lr=0.05,
            validity_weight=1.0,
            input_proximity_weight=1.0,
            latent_proximity_weight=1.0,
            latent_jitter_std=args.latent_jitter_std,
        )
        print(
            "Candidate diversification: "
            f"local_cfs={args.n_local_cfs}, latent_jitter_std={args.latent_jitter_std}"
        )

        class TorchModelWrapper:
            def predict(self, df: pd.DataFrame) -> np.ndarray:
                x = ohe_transformer.transform(df[num_cols + cat_cols])
                x_t = torch.tensor(x, dtype=torch.float32, device=device)
                with torch.no_grad():
                    probs = black_box_clf(x_t).detach().cpu().numpy()
                return (probs[:, 1] >= 0.5).astype(int)

        model = TorchModelWrapper()
        feature_cols = num_cols + cat_cols
        test_features = test_df[feature_cols]
        affected = test_features[model.predict(test_features) == 0]
        print(f"Affected instances: {len(affected)}")

        train_for_glance = train_df[feature_cols + ["target"]]
        glance = GLANCE(
            model=model,
            initial_clusters=args.initial_clusters,
            final_clusters=args.final_clusters,
            num_local_counterfactuals=args.n_local_cfs,
            latent_heuristic_weight=args.latent_weight,
            random_seed=args.seed,
            verbose=True,
        )
        glance.fit(
            X=train_for_glance.drop(columns=["target"]),
            y=train_for_glance["target"],
            train_dataset=train_for_glance,
            cf_generator=tabcf,
            latent_encoder=tabcf.encode_instances if args.latent_weight > 0 else None,
            numeric_features_names=num_cols,
            categorical_features_names=cat_cols,
        )

        eff, cost, clusters, clusters_res, chosen_actions, final_costs = glance.explain_group(affected)
        if not hasattr(glance, "final_candidate_actions"):
            raise RuntimeError("Post-hoc re-selection is not possible without candidate action pools.")

        pools, results = compare_selection_strategies(
            model=model,
            instances=affected,
            clusters=glance.final_cluster_instances,
            cluster_expl_actions=glance.final_candidate_actions,
            dist_func_dataframe=glance.dist_func_dataframe,
            numerical_features_names=num_cols,
            categorical_features_names=cat_cols,
            strategies=args.selection_strategies,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            tau=args.tau,
            effectiveness_weight=args.effectiveness_weight,
            cost_weight=args.cost_weight,
            balance_weight=args.balance_weight,
            constraint_weight=args.constraint_weight,
            relative_effectiveness_threshold=args.relative_effectiveness_threshold,
            numerical_feature_ranges=numerical_feature_ranges,
            numerical_change_tolerance_ratio=args.numerical_change_tolerance_ratio,
            numerical_change_absolute_tolerance=args.numerical_change_absolute_tolerance,
        )
        elapsed = time.perf_counter() - start_time
        run_config = {
            **vars(args),
            "model_resolved": "tabcf-mlp",
            "device_resolved": device,
            "train_size": len(train_df),
            "test_size": len(test_df),
            "affected_instances": len(affected),
            "numerical_feature_ranges": numerical_feature_ranges,
            "baseline_explain_group_effectiveness": int(eff),
            "baseline_explain_group_mean_cost": float(cost / eff) if eff else None,
            "elapsed": _format_elapsed(elapsed),
        }
        paths_saved = save_outputs(
            output_dir=output_dir,
            pools=pools if args.save_candidate_pools else {},
            results=results,
            final_clusters=glance.final_cluster_instances,
            run_config=run_config,
            elapsed_time=elapsed,
            errors_and_warnings=warnings,
        )
        metrics_df = build_comparison_metrics(results, elapsed_time=elapsed)
        print_concise_interpretation(metrics_df)
        print(f"\nSaved TabGLANCE comparison outputs to: {output_dir}")
        for label, path in paths_saved.items():
            print(f"- {label}: {path}")
        return output_dir
    finally:
        os.chdir(old_cwd)


def main() -> None:
    args = _parse_args()
    if args.mode == "post-hoc":
        print("Post-hoc analysis mode selected.")
        if args.candidate_pools_json is None:
            print("Post-hoc re-selection is not possible without candidate action pools.")
        if args.selected_actions_json is None:
            print("No --selected-actions-json provided; nothing else to analyze.")
        else:
            from .io_utils import write_json
            from .actionability import ADULT_FEATURE_ACTIONABILITY, actionability_violation
            data = json.loads(Path(args.selected_actions_json).read_text(encoding="utf-8"))
            report = {}
            for strategy, records in data.items():
                report[strategy] = []
                for record in records:
                    action = record.get("selected_action", {})
                    report[strategy].append({
                        "cluster_id": record.get("cluster_id"),
                        "action_id": record.get("action_id"),
                        **actionability_violation(action, ADULT_FEATURE_ACTIONABILITY),
                    })
            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / "post_hoc_actionability_report.json", report)
            print(f"Saved post-hoc actionability report to: {out / 'post_hoc_actionability_report.json'}")
        return
    run_full(args)


if __name__ == "__main__":
    main()
