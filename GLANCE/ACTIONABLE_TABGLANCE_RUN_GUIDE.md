# Actionable TabGLANCE Run Guide

This repository keeps the original TabGLANCE/TABCF pipeline and adds an
Actionable TabGLANCE final-selection layer.

## What changes?

The original pipeline is preserved:

1. TABCF generates local counterfactual candidates.
2. GLANCE clusters affected instances.
3. GLANCE merges clusters to the requested final explanation size.
4. The baseline selector chooses max-effectiveness actions.

Actionable TabGLANCE changes only step 4 by re-selecting from the final
candidate action pools using actionability-aware criteria.

## Baseline max-eff command

From the `GLANCE` directory:

```bash
cd /path/to/tabglance-feature-balance/GLANCE

python -u run_tabglance_adult.py \
  --initial-clusters 100 \
  --final-clusters 4 \
  --n-local-cfs 10 \
  --max-iter 250 \
  --latent-weight 0.5
```

## Full Actionable TabGLANCE command

```bash
cd /path/to/tabglance-feature-balance/GLANCE

python -m actionable_tabglance.run_actionable_tabglance \
  --dataset adult \
  --model tabcf-mlp \
  --candidate-generator tabcf \
  --initial-clusters 100 \
  --final-clusters 4 \
  --n-local-cfs 10 \
  --max-iter 250 \
  --latent-weight 0.5 \
  --selection-strategies max-eff actionable-cost-aware actionable-filter-cost-threshold \
  --alpha 1.0 \
  --beta 0.2 \
  --gamma 0.5 \
  --tau 0.95 \
  --seed 42 \
  --output-dir outputs \
  --save-candidate-pools
```

Fallback script:

```bash
python scripts/run_actionable_tabglance.py \
  --dataset adult \
  --initial-clusters 100 \
  --final-clusters 4 \
  --n-local-cfs 10 \
  --max-iter 250 \
  --latent-weight 0.5 \
  --selection-strategies max-eff actionable-cost-aware actionable-filter-cost-threshold \
  --output-dir outputs \
  --save-candidate-pools
```

## Smoke test

Use this before a full run:

```bash
python -m actionable_tabglance.run_actionable_tabglance \
  --dataset adult \
  --initial-clusters 3 \
  --final-clusters 2 \
  --n-local-cfs 1 \
  --max-iter 20 \
  --latent-weight 0.5 \
  --selection-strategies max-eff actionable-cost-aware actionable-filter-cost-threshold \
  --output-dir outputs \
  --save-candidate-pools
```

## Environment check

```bash
python scripts/check_environment.py
```

## Sanity checks

```bash
python scripts/sanity_check_actionable_selection.py
```

## Google Colab

After cloning the repo and installing dependencies, run from the `GLANCE` folder:

```bash
%cd /content/tabglance-feature-balance/GLANCE

!python -m actionable_tabglance.run_actionable_tabglance \
  --dataset adult \
  --initial-clusters 100 \
  --final-clusters 4 \
  --n-local-cfs 10 \
  --max-iter 250 \
  --latent-weight 0.5 \
  --selection-strategies max-eff actionable-cost-aware actionable-filter-cost-threshold \
  --output-dir /content/actionable_outputs \
  --save-candidate-pools

!cp -r /content/actionable_outputs /content/drive/MyDrive/TabGLANCE_outputs/
```

Prefer writing logs/output to `/content` first, then copying to Drive. Writing
directly to Drive can be much slower.

## Output files

Each full run creates:

```text
outputs/actionable_tabglance_<timestamp>/
```

Inside it:

- `comparison_metrics.csv`
- `selected_actions_comparison.json`
- `selected_actions_readable.txt`
- `actionability_violation_report.csv`
- `candidate_pool_summary.csv`
- `candidate_actions_by_cluster.json`
- `final_clusters.json`
- `run_config.json`
- `environment_info.txt`
- `errors_and_warnings.txt`

## How to interpret outputs

Compare the three strategies:

1. `max-eff`: original TabGLANCE-style max-effectiveness selection.
2. `actionable-cost-aware`: score-based selection
   `score = alpha * effectiveness - beta * normalized_cost - gamma * violation_count`.
3. `actionable-filter-cost-threshold`: hard filter for zero hard violations and
   effectiveness above `tau`, then lowest cost; falls back if no valid action exists.

Key metrics:

- `global_effectiveness`: fraction of affected instances flipped by selected actions.
- `mean_recourse_cost`: mean cost among successfully flipped instances.
- `actionability_violation_rate`: selected actions with at least one hard violation.
- `invalid_feature_count`: total hard-restricted feature changes across selected actions.
- `invalid_features_selected`: unique hard-restricted features selected.

## Known limitations

- This first version changes only final selection. If every candidate action
  already changes `age` or `native.country`, final selection cannot fully remove
  violations. That points to a candidate-generation limitation.
- Semi-actionable and weakly actionable features are reported but not treated as
  hard violations by default.
- Large `hours.per.week`, `capital.gain`, and `capital.loss` changes are soft
  warnings, not hard violations.
- The Adult run uses the pretrained TABCF MLP artifacts from the repository even
  though the CLI keeps `--model xgb` for compatibility with the requested command
  shape.
