# GLANCE, TabGLANCE, and FTB-TabGLANCE on Adult Income

Minimal reproducible repository for comparing:

1. **GLANCE Global**, using DiCE as the local counterfactual generator.
2. **TabGLANCE**, using pretrained TabCF encoder/decoder models and an optional
   latent-aware cluster merge.
3. **FTB-TabGLANCE**, a TabGLANCE extension that diversifies the TabCF
   candidate pool and re-selects global actions using effectiveness, cost,
   numerical/categorical feature-type balance, and constraint violations.

The repository contains the runtime code, processed Adult data, pretrained
artifacts, progress/timing instrumentation, reference GLANCE/TabGLANCE logs,
and the source needed to reproduce FTB experiments without retraining.

## Reference results

Higher effectiveness is better; lower cost and lower feature-type bias are
better.

| Method | Effectiveness | Mean recourse cost | Mean feature-type bias |
|---|---:|---:|---:|
| GLANCE Global -- DiCE | **100.00%** | **4.7030** | **0.25000** |
| TabGLANCE -- TabCF, iter=250 | 99.26% | 10.8639 | 0.40625 |

The GLANCE reference actions all increase `capital.gain` by roughly 47k--58k.
They score well under the reported metrics but should be interpreted with
care: effectiveness and cost alone do not establish plausibility or real-world
actionability.

## Repository layout

```text
.
├── GLANCE/
│   ├── run_glance_baseline_adult.py
│   ├── run_tabglance_adult.py
│   ├── actionable_tabglance/        # FTB selection and evaluation runtime
│   ├── FEATURE_TYPE_BIAS_AWARE_TABGLANCE_RUN_GUIDE.md
│   ├── scripts/check_environment.py
│   ├── scripts/sanity_check_actionable_selection.py
│   └── src/glance/
├── TABCF/
│   ├── data/adult/
│   ├── src/
│   ├── tabcf/
│   └── utils_train.py
├── results/
│   ├── glance_global/
│   ├── tabglance_iter250/
│   └── comparison_summary.csv
├── requirements-mac.txt
└── README.md
```

## Included artifacts

No retraining is required. The repository includes:

```text
TABCF/data/adult/black_box_mlp_hidden_16.pkl
TABCF/tabcf/vae/ckpt/adult/
  num_encoding[min_max_torch]_num_loss[L2]_cat_actv[gumbel_softmax, tau=1.0]_cont_actv[sigmoid]_reparam/
    encoder.pt
    decoder.pt
```

Runtime data:

```text
TABCF/data/adult/train.csv
TABCF/data/adult/test.csv
TABCF/data/adult/info.json
TABCF/data/adult/X_num_train.npy
TABCF/data/adult/X_num_test.npy
TABCF/data/adult/X_cat_train.npy
TABCF/data/adult/X_cat_test.npy
TABCF/data/adult/y_train.npy
TABCF/data/adult/y_test.npy
```

## macOS setup

The verified environment uses Python 3.10 on Apple Silicon.

```bash
conda create -n tabglance-fb python=3.10 -y
conda activate tabglance-fb

python -m pip install --upgrade "pip<27" "setuptools<82" wheel
python -m pip install -r requirements-mac.txt

# libzero declares torch<2, while this repository is validated with torch 2.1.1.
python -m pip install libzero==0.0.3.dev7 --no-deps
python -m pip install torch==2.1.1

python -m pip install -e GLANCE
```

Verify dependencies and artifacts:

```bash
cd GLANCE
python scripts/check_environment.py
cd ..
```

## Smoke tests

Run these after cloning or changing dependencies.

### GLANCE smoke test

```bash
cd GLANCE

python -u run_glance_baseline_adult.py \
  --generator Dice \
  --n-affected 100 \
  --initial-clusters 3 \
  --final-clusters 2 \
  --n-local-cfs 1
```

### TabGLANCE smoke test

```bash
cd GLANCE

python -u run_tabglance_adult.py \
  --initial-clusters 3 \
  --final-clusters 2 \
  --n-local-cfs 1 \
  --max-iter 20 \
  --latent-weight 0.5 \
  --seed 13
```

Both commands should finish with `GLOBAL EFFECTIVENESS` and
`MEAN RECOURSE COST` and no traceback.

### FTB-TabGLANCE smoke test

This command validates candidate diversification, FTB re-selection, and all
structured output files. Its metrics are not research results because it uses
only 5 optimization iterations.

```bash
cd GLANCE
mkdir -p outputs
python scripts/sanity_check_actionable_selection.py

RUN_ID="ftb_smoke_i3_f2_cfs2_iter5_jitter005_seed42_$(date +%Y%m%d_%H%M%S)"

python -u -m actionable_tabglance.run_actionable_tabglance \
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
  --seed 42 \
  --device cpu \
  --run-name "$RUN_ID" \
  --output-dir outputs \
  --save-candidate-pools
```

## Full GLANCE run with realtime progress and log

```bash
cd GLANCE
mkdir -p outputs

STAMP=$(date +%Y%m%d_%H%M%S)
LOG="outputs/glance_global_adult_dice_i100_f4_cfs10_allfeat_seed13_${STAMP}.log"

caffeinate -dims python -u run_glance_baseline_adult.py \
  --generator Dice \
  --n-affected 999999 \
  --initial-clusters 100 \
  --final-clusters 4 \
  --n-local-cfs 10 \
  2>&1 | tee "$LOG"
```

## Full TabGLANCE run with realtime progress and log

```bash
cd GLANCE
mkdir -p outputs

STAMP=$(date +%Y%m%d_%H%M%S)
LOG="outputs/tabglance_adult_i100_f4_cfs10_iter250_latent05_seed13_${STAMP}.log"

caffeinate -dims python -u run_tabglance_adult.py \
  --initial-clusters 100 \
  --final-clusters 4 \
  --n-local-cfs 10 \
  --max-iter 250 \
  --latent-weight 0.5 \
  --seed 13 \
  2>&1 | tee "$LOG"
```

`python -u` provides unbuffered output, `2>&1 | tee` displays progress while
saving the complete log, and `caffeinate -dims` prevents macOS sleep during the
run.

## Full FTB-TabGLANCE run with realtime progress and log

```bash
cd GLANCE
mkdir -p outputs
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

The complete explanation of the score, candidate-pool diversification,
monitoring commands, and generated files is in
[`GLANCE/FEATURE_TYPE_BIAS_AWARE_TABGLANCE_RUN_GUIDE.md`](GLANCE/FEATURE_TYPE_BIAS_AWARE_TABGLANCE_RUN_GUIDE.md).

## Results

See [`results/README.md`](results/README.md) and
[`results/comparison_summary.csv`](results/comparison_summary.csv).

## Upstream attribution

This repository builds on:

- [AutoFairAthenaRC/GLANCE](https://github.com/AutoFairAthenaRC/GLANCE)
- [pearngoc/PPNCKH](https://github.com/pearngoc/PPNCKH)

No new license is asserted by this packaging repository. Preserve upstream
copyright and licensing terms when redistributing or modifying vendored code.
