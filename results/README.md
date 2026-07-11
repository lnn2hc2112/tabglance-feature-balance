# Reference outputs

This directory contains only the two outputs used for the GLANCE versus
TabGLANCE comparison.

## GLANCE Global

```text
results/glance_global/
  glance_global_adult_dice_i100_f4_cfs10_allfeat_seed13_20260711_190051.log
```

- Effectiveness: 13,503 / 13,503 = 100.00%
- Mean recourse cost: 4.7030
- Mean feature-type bias: 0.2500
- Runtime: 19.98 seconds
- Final actions: four numerical-only `capital.gain` actions

## TabGLANCE, max_iter=250

```text
results/tabglance_iter250/
  tabglance_local_i100_f4_cfs10_iter250_latent05.log
```

- Effectiveness: 13,403 / 13,503 = 99.26%
- Mean recourse cost: 10.8639
- Comparable recalculated mean feature-type bias: 0.40625

The historical TabGLANCE log predates numerical-noise canonicalization. The
comparable bias in `comparison_summary.csv` was recalculated using
`abs(numerical_changed / 4 - categorical_changed / 8)` with small numerical
deltas treated as no change.
