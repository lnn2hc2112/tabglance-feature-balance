# Feature-Type Bias-Aware TabGLANCE Experiment Report

## 1. Experiment information

- Proposed method: **Feature-Type Bias-Aware TabGLANCE** (`FTB-TabGLANCE`)
- Dataset: Adult Census Income
- Run date: 2026-07-10
- Run ID:

```text
ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541
```

- Structured output directory:
  [`outputs/ftb_adult_..._20260710_204541`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/)
- Full terminal log:
  [`outputs/ftb_adult_..._20260710_204541.log`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541.log)

## 2. Research motivation

TabGLANCE creates a small set of global counterfactual actions for groups of affected instances. The original GLANCE objectives focus on:

1. High effectiveness: actions should flip the predictions of as many affected instances as possible.
2. Low recourse cost: the required changes should not be unnecessarily large.
3. Small explanation size: the number of global actions should remain compact and interpretable.

TABCF is used as the local counterfactual generator because it supports mixed tabular data containing both numerical and categorical features. However, after local counterfactuals are clustered, merged, and selected as global actions, the final actions may again become biased toward one feature type.

This experiment therefore asks:

> Can global counterfactual actions achieve a better balance between numerical and categorical feature utilization while maintaining high effectiveness, reasonable cost, and measurable constraint quality?

The proposed method does not claim to generate fully actionable recourse. Actionability constraints are retained as evaluation metrics and as a secondary penalty.

## 3. Implemented changes

### 3.1. Candidate-pool diversification

TABCF is run with multiple local-CF restarts. Previously, each restart began at the same latent representation. The FTB version adds seeded Gaussian latent jitter to all restarts after the first one:

```text
latent_jitter_std = 0.05
```

The initialization becomes:

```text
Restart 1: z_start = z_original
Restarts 2..10: z_start = z_original + Gaussian noise
```

The first restart preserves the original TABCF initialization. Later restarts begin at slightly different latent positions to diversify candidate actions without changing the VAE architecture or retraining the pretrained models.

The random seed is fixed at `42`, so the diversification process remains reproducible.

### 3.2. Numerical reconstruction-noise removal

The VAE decoder can produce extremely small numerical deltas, for example:

```text
capital.loss +0.000001
```

If every non-zero delta is counted as a feature change, floating-point reconstruction noise will incorrectly increase numerical sparsity and feature-type bias.

FTB canonicalizes each action using a feature-range-aware threshold:

```text
threshold(feature)
= max(absolute_tolerance,
      feature_range × tolerance_ratio)
```

The experiment uses:

```text
numerical_change_tolerance_ratio = 0.0001
numerical_change_absolute_tolerance = 0.000001
```

Training-data feature ranges:

| Feature | Range |
|---|---:|
| `age` | 73 |
| `capital.gain` | 99,999 |
| `capital.loss` | 4,356 |
| `hours.per.week` | 98 |

### 3.3. Feature-type metrics

The Adult dataset contains 4 numerical and 8 categorical features. Therefore, feature-type balance cannot be measured using raw change counts alone. Each feature-type utilization value is normalized by the number of available features of that type.

Numerical sparsity:

```text
S_num = numerical_changed_count / total_numerical_features
```

Categorical sparsity:

```text
S_cat = categorical_changed_count / total_categorical_features
```

Feature-type bias:

```text
Bias = |S_num - S_cat|
```

Feature-type balance score:

```text
Balance = 1 - Bias
```

Interpretation:

- Lower `Bias` is better.
- Higher `Balance` is better.
- `Bias = 0` means the normalized numerical and categorical utilization rates are equal.
- The metric does not force the raw numerical and categorical change counts to be identical.

### 3.4. Relative effectiveness gate

Each final cluster has a different maximum achievable effectiveness. FTB therefore does not use an absolute threshold such as `effectiveness >= 0.95`.

A candidate is eligible when:

```text
candidate_effectiveness
>= rho × maximum_effectiveness_in_cluster
```

The experiment uses:

```text
rho = 0.90
```

Thus, an FTB candidate must retain at least 90% of the best effectiveness available in the same cluster.

### 3.5. FTB selection score

Among candidates that pass the relative effectiveness gate, FTB selects the action using:

```text
FTB Score
= effectiveness_weight × effectiveness
- cost_weight × normalized_cost
- balance_weight × feature_type_bias
- constraint_weight × normalized_violation_count
```

Weights used in this run:

```text
effectiveness_weight = 1.0
cost_weight          = 0.2
balance_weight       = 0.5
constraint_weight    = 0.1
```

Feature-type balance is the primary new objective. Constraint violations are measured and penalized, but they are not used as a hard filter because the current candidate pools contain no fully valid candidates.

## 4. Run configuration

```text
dataset                       = adult
model                         = tabcf-mlp
candidate_generator           = tabcf
initial_clusters              = 100
final_clusters                = 4
n_local_cfs                   = 10
max_iter                      = 250
latent_weight                 = 0.5
latent_jitter_std             = 0.05
relative_effectiveness_threshold = 0.90
seed                          = 42
device                        = cpu
```

Two selection strategies were evaluated on the same candidate pools:

1. `max-eff`: the baseline that selects the maximum-effectiveness candidate.
2. `feature-type-bias-aware`: the proposed FTB selection strategy.

The actual black-box model is the pretrained TABCF `BBMLPCLF`, correctly recorded as:

```text
model_resolved = tabcf-mlp
```

## 5. Runtime environment

```text
Python: 3.10.4
Platform: macOS 15.6 ARM64
PyTorch: 2.1.1
NumPy: 1.23.5
Pandas: 1.5.3
Scikit-learn: 1.1.3
CUDA: False
Device: CPU
```

Source: [`environment_info.txt`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/environment_info.txt)

## 6. Completion status

The run completed successfully:

- No `Traceback` was found.
- No `ERROR` was found.
- No `KeyboardInterrupt` was found.
- The log ends with the complete list of saved output files.
- `errors_and_warnings.txt` is empty.

Runtime:

```text
GLANCE explain_group: 7 minutes 39 seconds
Complete pipeline:    7 minutes 50 seconds
```

Most of the runtime was spent on TABCF local counterfactual generation for 100 clusters × 10 local CFs × 250 iterations.

## 7. Overall results

| Metric | TabGLANCE `max-eff` | FTB-TabGLANCE | FTB change from baseline |
|---|---:|---:|---:|
| Global effectiveness | 98.56% | 94.34% | -4.22 percentage points |
| Successfully flipped affected instances | 13,309 | 12,739 | -570 |
| Mean recourse cost | 13.2795 | 10.9967 | -17.19% |
| Mean feature-type bias | 0.28125 | 0.18750 | -33.33% |
| Mean balance score | 0.71875 | 0.81250 | +13.04% |
| Mean numerical sparsity | 0.68750 | 0.62500 | -9.09% |
| Mean categorical sparsity | 0.40625 | 0.43750 | +7.69% |
| Hard violation count | 9 | 10 | +1 |
| Average violations per action | 2.25 | 2.50 | +0.25 |
| Actionability violation rate | 100% | 100% | No change |

Source: [`comparison_metrics.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/comparison_metrics.csv)

### 7.1. Interpretation

FTB achieved its two primary goals in this run:

1. Feature-type bias decreased by 33.33%.
2. Mean recourse cost decreased by 17.19%.

Global effectiveness remained above 94%, but it dropped by 4.22 percentage points relative to max-eff. This corresponds to 570 fewer affected instances being successfully flipped.

Constraint performance did not improve. The violation rate remained at 100%, and the total hard violation count increased from 9 to 10.

The run should therefore be treated as a **promising proof of concept**, not as the final optimized configuration.

## 8. Feature-utilization changes

Baseline `max-eff`:

```text
Numerical changes   = 11
Categorical changes = 13
Total changes       = 24
```

FTB:

```text
Numerical changes   = 10
Categorical changes = 14
Total changes       = 24
```

FTB did not reduce the total number of feature changes. Instead, it redistributed utilization:

- numerical utilization decreased;
- categorical utilization increased;
- normalized numerical and categorical sparsity became closer;
- numerical changes with lower recourse cost were preferred.

Therefore, the improved balance and cost do not mean that the selected actions became more sparse in terms of the total number of changed features.

## 9. Final-cluster analysis

### 9.1. Cluster 0 — FTB retained the baseline action

```text
Cluster size: 2,829
Selected action ID: 2
Effectiveness: 68.61%
Cost: 8.9489
Bias: 0.125
Balance: 0.875
Violations: 2
```

Action:

```text
age +10.95
hours.per.week +46.41
education -> Bachelors
occupation -> Prof-specialty
native.country -> Other
```

FTB and max-eff selected the same action because the maximum-effectiveness candidate already had low feature-type bias and a competitive FTB score.

### 9.2. Cluster 46 — Better balance, worse constraint quality

| Metric | Max-eff | FTB |
|---|---:|---:|
| Effectiveness | 98.47% | 96.45% |
| Cost | 16.8800 | 16.3816 |
| Bias | 0.375 | 0.250 |
| Balance | 0.625 | 0.750 |
| Violations | 2 | 3 |

FTB action:

```text
age +5.07
capital.loss +3,643.30
hours.per.week +34.56
education -> Doctorate
marital.status -> Separated
occupation -> Transport-moving
native.country -> Other
```

FTB reduced bias and cost but introduced an additional `marital.status` change, increasing the violation count from 2 to 3. `education -> Doctorate` was also reported as a high-effort semi-actionable change.

This cluster is responsible for the increase in total hard violations from 9 to 10.

### 9.3. Cluster 88 — Main source of cost and bias improvement

| Metric | Max-eff | FTB |
|---|---:|---:|
| Effectiveness | 99.87% | 91.97% |
| Cost | 20.9224 | 11.2997 |
| Bias | 0.500 | 0.250 |
| Balance | 0.500 | 0.750 |
| Violations | 3 | 3 |

FTB action:

```text
age -2.77
capital.gain -1,264
hours.per.week +73.41
education -> Assoc-acdm
marital.status -> Married-civ-spouse
occupation -> Exec-managerial
native.country -> Other
```

Cluster 88 produced the largest trade-off:

- Cost decreased by approximately 46%.
- Bias was reduced by half.
- Effectiveness decreased by almost 8 percentage points.

The selected candidate remains unrealistic because it decreases age, increases weekly working hours by more than 73 hours, and changes marital/native-country features.

### 9.4. Cluster 90 — Lower cost without a balance improvement

| Metric | Max-eff | FTB |
|---|---:|---:|
| Effectiveness | 62.48% | 58.69% |
| Cost | 17.9727 | 14.7883 |
| Bias | 0.125 | 0.125 |
| Balance | 0.875 | 0.875 |
| Violations | 2 | 2 |

FTB action:

```text
age +44.57
hours.per.week +58.66
education -> Bachelors
occupation -> Prof-specialty
native.country -> Other
```

FTB did not improve feature-type balance in this cluster. The alternative action was selected mainly because of its lower cost, while effectiveness decreased by 3.79 percentage points.

Detailed sources:

- [`selected_actions_readable.txt`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/selected_actions_readable.txt)
- [`feature_type_balance_report.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/feature_type_balance_report.csv)

## 10. Candidate-pool analysis

| Cluster | Candidate count | FTB eligible (`rho=0.90`) | Eligible rate | Minimum bias | Minimum eligible bias |
|---|---:|---:|---:|---:|---:|
| 0 | 110 | 2 | 1.82% | 0.125 | 0.125 |
| 46 | 350 | 15 | 4.29% | 0.125 | 0.250 |
| 88 | 450 | 2 | 0.44% | 0.125 | 0.250 |
| 90 | 90 | 18 | 20.00% | 0.125 | 0.125 |
| **Total** | **1,000** | **37** | **3.70%** | — | — |

All selected FTB actions passed the relative effectiveness gate:

```text
ftb_gate_fallback_count = 0
```

The candidate pools contain:

- 64 feature-change masks;
- 144 categorical-action patterns.

This indicates that the pool contains multiple action patterns. However, only 3.70% of candidates retain at least 90% of their cluster-best effectiveness.

Cluster 88 is the clearest bottleneck:

```text
450 total candidates
2 eligible candidates
```

Low-bias candidates exist, but most do not achieve sufficient effectiveness. This limitation forces FTB to trade effectiveness for lower cost and bias.

The current run does not yet prove that latent jitter improves diversification relative to the original process because a matched control run with the following setting has not been completed:

```text
latent_jitter_std = 0
```

Sources:

- [`candidate_pool_summary.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/candidate_pool_summary.csv)
- [`candidate_actions_by_cluster.json`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/candidate_actions_by_cluster.json)

## 11. Constraint-aware evaluation

All four clusters have:

```text
valid_candidate_count = 0
min_violation_count = 2
```

Hard-feature violations in the selected FTB actions:

- `age`: changed by all 4 actions.
- `native.country`: changed by all 4 actions.
- `marital.status`: changed by 2 actions.

Result:

```text
Actionability violation rate = 100%
Hard violation count         = 10
Average violations/action    = 2.5
```

Common soft warnings:

- `hours.per.week change greater than 40`;
- `very large capital.gain/loss change`;
- `education -> Doctorate is high-effort semi-actionable`.

The outputs should therefore be described as **global counterfactual explanations**, not as actionable recourse recommendations.

Source: [`actionability_violation_report.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/actionability_violation_report.csv)

## 12. Experimental-hypothesis assessment

### Hypothesis 1

> FTB-TabGLANCE can reduce feature-type bias.

**Result:** Supported in this run.

```text
0.28125 -> 0.18750
33.33% reduction
```

### Hypothesis 2

> FTB-TabGLANCE can reduce recourse cost.

**Result:** Supported in this run.

```text
13.2795 -> 10.9967
17.19% reduction
```

### Hypothesis 3

> FTB-TabGLANCE can maintain effectiveness close to the baseline.

**Result:** Partially supported.

Effectiveness remained above 94%, but dropped by 4.22 percentage points. This reduction is larger than the preferred target of approximately 1–2 percentage points.

### Hypothesis 4

> Constraint-aware scoring prevents constraint performance from becoming worse.

**Result:** Not supported.

```text
Hard violations: 9 -> 10
Violation rate:  100% -> 100%
```

The primary cause is that `constraint_weight=0.1` was not strong enough to prevent cluster 46 from selecting a candidate with one additional hard violation.

## 13. Experiment limitations

1. Only one random seed (`42`) was evaluated.
2. Only the Adult dataset was evaluated.
3. No matched `latent_jitter_std=0` control run is available to isolate the effect of diversification.
4. Weight and relative-threshold ablations have not yet been completed.
5. The candidate pools contain no fully valid actionability candidates.
6. Cluster 88 has very few high-effectiveness, low-bias candidates.
7. Feature-type balance does not guarantee causal validity, plausibility, or real-world feasibility.
8. Several selected actions remain unrealistic, especially those involving age, weekly working hours, capital gain/loss, and native country.

## 14. Recommended next steps

### 14.1. Add a no-worse-than-baseline constraint guard

Within each cluster, allow FTB to select only candidates satisfying:

```text
candidate.violation_count
<= max_eff_candidate.violation_count
```

This guard would prevent cluster 46 from increasing its violation count from 2 to 3.

### 14.2. Perform post-hoc tuning on the saved candidate pool

The complete candidate pool has already been saved, so TABCF does not need to be rerun immediately. Suggested values:

```text
rho ∈ {0.90, 0.92, 0.95, 0.98}
balance_weight ∈ {0.25, 0.40, 0.50}
constraint_weight ∈ {0.10, 0.20, 0.30}
```

Optimization targets:

- Effectiveness reduction no greater than 1–2 percentage points.
- Feature-type bias clearly below the baseline.
- Cost no greater than the baseline.
- Hard violations no greater than the baseline.

### 14.3. Diversification ablation

Compare identical configurations and seeds using:

```text
latent_jitter_std = 0.00
latent_jitter_std = 0.05
```

Metrics to compare:

- number of unique feature masks;
- number of unique categorical patterns;
- FTB-eligible candidate count;
- minimum eligible bias;
- global effectiveness, cost, and bias after selection.

### 14.4. Multi-seed evaluation

After selecting the score weights and constraint guard, run at least three seeds and report mean ± standard deviation.

### 14.5. Additional datasets

If time permits, add datasets with different numerical/categorical feature ratios to demonstrate that feature-type-bias-aware selection is not specific to Adult.

## 15. Conclusion

The first FTB-TabGLANCE run demonstrates that the research direction is feasible:

> Compared with maximum-effectiveness selection, FTB-TabGLANCE reduced feature-type bias by 33.33% and mean recourse cost by 17.19%, while maintaining 94.34% global effectiveness.

However, the improvement required a 4.22-percentage-point effectiveness trade-off and did not improve constraint violations. The result should therefore be treated as a proof of concept and as the basis for post-hoc tuning, a constraint guard, and diversification ablations.

## 16. Output files

| File | Purpose |
|---|---|
| [`comparison_metrics.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/comparison_metrics.csv) | Overall max-eff versus FTB comparison |
| [`feature_type_balance_report.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/feature_type_balance_report.csv) | Per-cluster numerical/categorical utilization, bias, and score |
| [`candidate_pool_summary.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/candidate_pool_summary.csv) | Pool size, eligibility, minimum bias, and constraint summary |
| [`candidate_actions_by_cluster.json`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/candidate_actions_by_cluster.json) | All 1,000 candidate actions |
| [`selected_actions_comparison.json`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/selected_actions_comparison.json) | Selected action records for each strategy |
| [`selected_actions_readable.txt`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/selected_actions_readable.txt) | Human-readable selected actions |
| [`actionability_violation_report.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/actionability_violation_report.csv) | Constraint violations and soft warnings |
| [`final_clusters.json`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/final_clusters.json) | Membership of the four final clusters |
| [`run_config.json`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/run_config.json) | Reproducible experiment configuration |
| [`environment_info.txt`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/environment_info.txt) | Python, OS, and dependency versions |
| [`errors_and_warnings.txt`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/errors_and_warnings.txt) | Pipeline-level errors and warnings; empty for this run |

