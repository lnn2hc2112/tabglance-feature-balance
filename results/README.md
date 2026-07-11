# Curated experiment outputs

This directory contains the primary outputs used in the comparison table in
the repository README.

[`comparison_summary.csv`](comparison_summary.csv) provides one compact,
machine-readable table across all reference methods. Its actionable-run bias
values were recalculated from the selected actions with the same normalized
definition used by FTB.

## GLANCE Global

```text
results/glance_global/
  glance_global_adult_dice_i100_f4_cfs10_allfeat_seed13_20260711_190051.log
```

Final metrics:

- Effectiveness: 13,503 / 13,503 = 100.00%
- Mean recourse cost: 4.7030
- Mean feature-type bias: 0.2500
- Runtime: 19.98 seconds
- Four final actions; all modify only `capital.gain`

## TabGLANCE, max_iter=250

```text
results/tabglance_iter250/
  tabglance_local_i100_f4_cfs10_iter250_latent05.log
```

Final metrics:

- Effectiveness: 13,403 / 13,503 = 99.26%
- Mean recourse cost: 10.8639
- Comparable recalculated mean feature-type bias: 0.40625

The raw log predates the numerical-noise tolerance used by FTB. Its printed
bias values should not be compared directly without canonicalization.

## Actionable TabGLANCE

```text
results/actionable/actionable_tabglance_20260709_164605/
```

Use `comparison_metrics.csv`, `run_config.json`, and
`selected_actions_comparison.json` for analysis. All selected strategies report
a hard-actionability violation rate of 1.0 because no valid candidate was found
in any final cluster.

## FTB-TabGLANCE

```text
results/ftb/
  ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/
```

Use `comparison_metrics.csv`, `feature_type_balance_report.csv`,
`run_config.json`, and `selected_actions_comparison.json` for analysis.

The reference FTB selection achieves:

- Effectiveness: 94.34%
- Mean recourse cost: 10.9967
- Mean feature-type bias: 0.1875
- Mixed numerical/categorical actions: 4 / 4
