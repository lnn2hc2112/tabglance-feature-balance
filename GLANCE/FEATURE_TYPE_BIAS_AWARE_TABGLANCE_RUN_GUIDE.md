# Feature-Type Bias-Aware TabGLANCE — VS Code Run Guide

This guide runs two methods on the same generated candidate pools:

1. `max-eff`: the TabGLANCE-style effectiveness baseline.
2. `feature-type-bias-aware`: FTB-TabGLANCE, which balances effectiveness,
   normalized cost, numerical/categorical feature-type bias, and constraint
   violations.

The TABCF architecture and pretrained VAE are unchanged. Candidate-pool
diversification is introduced through reproducible latent jitter across local-CF
restarts. The first restart remains the original TABCF initialization.

## 1. Open the repository in VS Code

From the macOS Terminal:

```bash
cd /path/to/tabglance-feature-balance
open -a "Visual Studio Code" .
```

In VS Code, choose **Terminal → New Terminal**.

## 2. Activate the verified Conda environment

```bash
source /opt/homebrew/Caskroom/miniconda/base/etc/profile.d/conda.sh
conda activate tabglance-ngoc
export PATH="$CONDA_PREFIX/bin:$PATH"
hash -r

which python
python --version
```

Expected interpreter:

```text
/opt/homebrew/Caskroom/miniconda/base/envs/tabglance-ngoc/bin/python
Python 3.10.4
```

## 3. Enter the GLANCE directory

```bash
cd /path/to/tabglance-feature-balance/GLANCE
mkdir -p outputs
```

## 4. Verify the environment and the new selection logic

```bash
python scripts/check_environment.py
python scripts/sanity_check_actionable_selection.py
```

The second command should finish with:

```text
Actionable and feature-type selection sanity checks passed.
```

## 5. Optional smoke test

The smoke test validates the complete pipeline and output files. Its metrics are
not research results because `max_iter=5` and only three initial clusters are
used.

```bash
set -o pipefail

RUN_ID="ftb_smoke_i3_f2_cfs2_iter5_jitter005_seed42_$(date +%Y%m%d_%H%M%S)"

caffeinate -dims python -u -m actionable_tabglance.run_actionable_tabglance \
  --dataset adult \
  --model tabcf-mlp \
  --candidate-generator tabcf \
  --initial-clusters 3 \
  --final-clusters 2 \
  --n-local-cfs 2 \
  --max-iter 5 \
  --latent-weight 0.5 \
  --latent-jitter-std 0.05 \
  --selection-strategies max-eff feature-type-bias-aware \
  --effectiveness-weight 1.0 \
  --cost-weight 0.2 \
  --balance-weight 0.5 \
  --constraint-weight 0.1 \
  --relative-effectiveness-threshold 0.90 \
  --numerical-change-tolerance-ratio 0.0001 \
  --seed 42 \
  --device cpu \
  --run-name "$RUN_ID" \
  --output-dir outputs \
  --save-candidate-pools \
  2>&1 | tee "outputs/${RUN_ID}.log"
```

Verify that both the structured output folder and terminal log exist:

```bash
ls -lh "outputs/${RUN_ID}.log"
ls -lh "outputs/${RUN_ID}"
```

## 6. Full research run (`max_iter=250`)

This is the recommended first full experiment. The run name encodes all major
settings so later experiments do not overwrite or become confused with it.

```bash
set -o pipefail

RUN_ID="ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_$(date +%Y%m%d_%H%M%S)"

caffeinate -dims python -u -m actionable_tabglance.run_actionable_tabglance \
  --dataset adult \
  --model tabcf-mlp \
  --candidate-generator tabcf \
  --initial-clusters 100 \
  --final-clusters 4 \
  --n-local-cfs 10 \
  --max-iter 250 \
  --latent-weight 0.5 \
  --latent-jitter-std 0.05 \
  --selection-strategies max-eff feature-type-bias-aware \
  --effectiveness-weight 1.0 \
  --cost-weight 0.2 \
  --balance-weight 0.5 \
  --constraint-weight 0.1 \
  --relative-effectiveness-threshold 0.90 \
  --numerical-change-tolerance-ratio 0.0001 \
  --numerical-change-absolute-tolerance 0.000001 \
  --seed 42 \
  --device cpu \
  --run-name "$RUN_ID" \
  --output-dir outputs \
  --save-candidate-pools \
  2>&1 | tee "outputs/${RUN_ID}.log"
```

On the previously verified Mac setup, `max_iter=250` took roughly 7–15 minutes.
Latent jitter does not add optimization steps because it diversifies the same 10
local-CF restarts. Runtime can still vary with CPU load and terminal rendering.

## 7. Monitor the run from a second VS Code terminal

Find the newest full log:

```bash
LATEST_LOG=$(ls -t outputs/ftb_adult_i100_f4_cfs10_iter250_*.log | head -1)
echo "$LATEST_LOG"
tail -f "$LATEST_LOG"
```

Press `Ctrl+C` only in the second terminal to stop `tail`; this does not stop the
experiment running in the first terminal.

For a one-time status check:

```bash
LATEST_LOG=$(ls -t outputs/ftb_adult_i100_f4_cfs10_iter250_*.log | head -1)
tail -n 40 "$LATEST_LOG"
```

## 8. Locate the completed output

If the original terminal still has `RUN_ID`:

```bash
echo "Log: outputs/${RUN_ID}.log"
echo "Structured results: outputs/${RUN_ID}"
ls -lh "outputs/${RUN_ID}"
```

From a fresh terminal:

```bash
LATEST_DIR=$(find outputs -maxdepth 1 -type d -name 'ftb_adult_i100_f4_cfs10_iter250_*' | sort | tail -1)
echo "$LATEST_DIR"
ls -lh "$LATEST_DIR"
```

## 9. Read the important result files

```bash
LATEST_DIR=$(find outputs -maxdepth 1 -type d -name 'ftb_adult_i100_f4_cfs10_iter250_*' | sort | tail -1)

column -s, -t < "$LATEST_DIR/comparison_metrics.csv"
column -s, -t < "$LATEST_DIR/candidate_pool_summary.csv"
column -s, -t < "$LATEST_DIR/feature_type_balance_report.csv"
sed -n '1,240p' "$LATEST_DIR/selected_actions_readable.txt"
```

Key files:

- `comparison_metrics.csv`: baseline versus FTB global metrics.
- `feature_type_balance_report.csv`: per-cluster numerical/categorical sparsity,
  feature-type bias, balance score, effectiveness, cost, and FTB score.
- `candidate_pool_summary.csv`: pool size, relative-gate eligible count, minimum
  bias, and constraint validity.
- `actionability_violation_report.csv`: constraint violations retained as an
  evaluation metric rather than a fully-actionable claim.
- `candidate_actions_by_cluster.json`: complete diversified candidate pools for
  later Pareto and weight analysis.
- `selected_actions_readable.txt`: human-readable actions.
- `run_config.json`: exact hyperparameters needed to reproduce the run.
- `environment_info.txt`: Python, OS, and dependency versions.
- `outputs/<RUN_ID>.log`: complete terminal output captured by `tee`.

## 10. Interpretation criteria

Lower is better:

- `mean_recourse_cost`
- `mean_feature_type_bias`
- `mean_numerical_sparsity`
- `mean_categorical_sparsity`
- `actionability_violation_rate`
- `average_violation_count_per_action`

Higher is better:

- `global_effectiveness`
- `mean_feature_type_balance_score`
- `ftb_eligible_candidate_count`

The first full run is promising when FTB-TabGLANCE reduces feature-type bias
clearly while keeping global effectiveness close to `max-eff` and avoiding a
large cost or constraint-violation increase.

## 11. Do not run `max_iter=5000` yet

First inspect the `max_iter=250` candidate pool. If most clusters still have only
one FTB-eligible candidate, tune diversification (`latent-jitter-std`, multiple
seeds, or local-CF count) before increasing optimization iterations.
