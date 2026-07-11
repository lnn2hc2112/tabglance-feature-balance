# GLANCE runtime package

This directory contains the GLANCE core plus Adult Income experiment runners:

- `run_glance_baseline_adult.py`: GLANCE with DiCE candidates.
- `run_tabglance_adult.py`: GLANCE with TabCF candidates and optional latent
  merge distance.
- `actionable_tabglance/run_actionable_tabglance.py`: candidate-pool evaluation
  and FTB-TabGLANCE re-selection (`feature-type-bias-aware`).

Installation and experiment commands are documented in the repository-level
[`README.md`](../README.md). The detailed FTB workflow is in
[`FEATURE_TYPE_BIAS_AWARE_TABGLANCE_RUN_GUIDE.md`](FEATURE_TYPE_BIAS_AWARE_TABGLANCE_RUN_GUIDE.md).
