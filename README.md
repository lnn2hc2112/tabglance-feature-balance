# TabGLANCE Feature-Balance Experiments

Reproducible research workspace for comparing four global counterfactual
explanation variants on the Adult Income dataset:

1. **GLANCE Global** with DiCE candidates.
2. **TabGLANCE** with TabCF latent-space candidates.
3. **Actionable TabGLANCE** with post-hoc constraint-aware selection.
4. **FTB-TabGLANCE** with diversified candidates and feature-type-bias-aware
   selection.

The repository includes the processed Adult data, pretrained TabCF encoder and
decoder, the pretrained black-box MLP, experiment runners, progress/timing
instrumentation, run guides, and curated reference outputs.

## Important interpretation

The current unrestricted GLANCE baseline achieves 100% effectiveness and the
lowest reported recourse cost by selecting four numerical-only actions that add
roughly 47k--58k to `capital.gain`. These results are strong under the reported
metrics but are not automatically plausible or actionable. FTB-TabGLANCE has
lower effectiveness but the lowest feature-type bias and mixed numerical plus
categorical actions.

Do not interpret feature-type balance as actionability. The reference
Actionable and FTB runs still report a 100% hard-constraint violation rate
because TabCF candidate generation did not enforce immutable-feature masks.

## Reference results

Lower cost and lower feature-type bias are better; higher effectiveness is
better. Bias values below use the normalized definition
`abs(numerical_changed / 4 - categorical_changed / 8)`.

| Method / selection | Effectiveness | Mean cost | Mean feature-type bias |
|---|---:|---:|---:|
| GLANCE Global -- DiCE | **100.00%** | **4.7030** | 0.25000 |
| TabGLANCE -- max effectiveness | 99.26% | 10.8639 | 0.40625 |
| FTB candidate pool -- max effectiveness | 98.56% | 13.2795 | 0.28125 |
| FTB-TabGLANCE | 94.34% | 10.9967 | **0.18750** |
| Actionable pool -- max effectiveness | 96.61% | 12.0967 | 0.31250 |
| Actionable -- cost-aware | 94.12% | 12.3101 | 0.28125 |
| Actionable -- filter/cost threshold | 96.10% | 12.9173 | 0.28125 |

Under these three metrics alone, GLANCE is the strongest overall baseline. For
the research objective of mixed numerical/categorical explanations,
FTB-TabGLANCE provides the best balance. See [`results/README.md`](results/README.md)
for caveats and output locations.

## Repository layout

```text
.
├── GLANCE/
│   ├── run_glance_baseline_adult.py
│   ├── run_tabglance_adult.py
│   ├── actionable_tabglance/
│   ├── src/glance/
│   └── docs/
├── TABCF/
│   ├── data/adult/
│   ├── tabcf/vae/ckpt/adult/
│   └── ...
├── results/
│   ├── glance_global/
│   ├── tabglance_iter250/
│   ├── actionable/
│   └── ftb/
├── requirements-mac.txt
└── README.md
```

## Included inference artifacts

The following files are bundled so retraining is not required:

```text
TABCF/data/adult/black_box_mlp_hidden_16.pkl
TABCF/tabcf/vae/ckpt/adult/
  num_encoding[min_max_torch]_num_loss[L2]_cat_actv[gumbel_softmax, tau=1.0]_cont_actv[sigmoid]_reparam/
    encoder.pt
    decoder.pt
```

Processed data is available at:

```text
TABCF/data/adult/train.csv
TABCF/data/adult/test.csv
TABCF/data/adult/info.json
```

## macOS setup

The validated local environment uses Python 3.10 on Apple Silicon.

```bash
conda create -n tabglance-fb python=3.10 -y
conda activate tabglance-fb

python -m pip install --upgrade "pip<27" "setuptools<82" wheel
python -m pip install -r requirements-mac.txt

# libzero declares torch<2, while the tested code uses torch 2.1.1.
# Install it without dependency resolution, then restore the tested torch.
python -m pip install libzero==0.0.3.dev7 --no-deps
python -m pip install torch==2.1.1

python -m pip install -e GLANCE
```

Verify the environment:

```bash
python -c "import torch, pandas, sklearn, dice_ml, zero; \
print('torch:', torch.__version__); \
print('pandas:', pandas.__version__); \
print('sklearn:', sklearn.__version__); \
print('zero.iter_batches:', hasattr(zero, 'iter_batches'))"
```

Expected core versions:

```text
torch: 2.1.1
pandas: 1.5.3
sklearn: 1.1.3
zero.iter_batches: True
```

## Run GLANCE Global baseline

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

The reference run used all features to match the unrestricted candidate search
space of the existing TabGLANCE runs. For a hard-actionability experiment, the
same immutable-feature policy must be enforced in every method, including
inside TabCF optimization.

## Run TabGLANCE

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

## Run Actionable TabGLANCE

```bash
cd GLANCE

caffeinate -dims python -u -m actionable_tabglance.run_actionable_tabglance \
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

## Run FTB-TabGLANCE

The detailed command, parameter meanings, smoke test, and output checks are in:

- [`GLANCE/FEATURE_TYPE_BIAS_AWARE_TABGLANCE_RUN_GUIDE.md`](GLANCE/FEATURE_TYPE_BIAS_AWARE_TABGLANCE_RUN_GUIDE.md)
- [`GLANCE/ACTIONABLE_TABGLANCE_RUN_GUIDE.md`](GLANCE/ACTIONABLE_TABGLANCE_RUN_GUIDE.md)

## Reproducibility notes

- GLANCE and the reference TabGLANCE run use seed 13.
- Actionable and FTB reference runs use seed 42.
- Cross-run comparisons are therefore descriptive. For publication-quality
  evidence, rerun every method with the same set of at least five seeds and
  report mean and standard deviation.
- GLANCE uses DiCE candidates and no latent metric. TabGLANCE and FTB use TabCF
  candidates and latent weight 0.5; `max_iter` is a TabCF-specific parameter.
- The current numerical cost can understate the real-world difficulty of
  extreme `capital.gain` changes. Report plausibility, data support,
  out-of-range rate, mixed-action rate, and actionability violations alongside
  effectiveness, cost, and feature-type bias.

## Upstream attribution

This workspace builds on:

- [AutoFairAthenaRC/GLANCE](https://github.com/AutoFairAthenaRC/GLANCE)
- [pearngoc/PPNCKH](https://github.com/pearngoc/PPNCKH)

No new license is asserted by this packaging repository. Preserve upstream
copyright and licensing terms when redistributing or modifying vendored code.
