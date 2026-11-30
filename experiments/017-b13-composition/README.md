# 017 - B13: B11 with the ingredient-composition head

Status: **Completed on development**, three seeds. B13 reached **0.2819 ± 0.0023**, versus B11 **0.2778 ± 0.0002**. All three paired intervals include zero; this run does not establish improvement. Main integration was requested on November 30, 2026; independent teammate review has not been recorded. See [RUN.md](RUN.md) and the original [run notes](results/RUN_NOTES.md).

## Question

Experiment [016 on the source branch](https://github.com/xychen5165/ECE539-Grp5-FoodNutritionEst/blob/b3560c3017e77f9a5b8f0650b13aefd014265ce3/experiments/016-ingredient-composition/README.md) showed, on frozen ViT-B/32 features, that predicting **total mass and each ingredient's share of the plate** and calculating the nutrients from Nutrition5k's per-gram table lowers the error compared with predicting the five totals directly (0.355 → 0.338). Does the same change help the best model, [B11](../013-b-clip-vitb16/README.md) (0.2778)?

## What changes from B11

Only the final layer and the loss. Everything else is imported unchanged from B11's training module.

| | B11 | B13 |
|---|---|---|
| Inputs | Original photo + natural crop | Same |
| Encoder | CLIP ViT-B/16, blocks 10–11 + post-LN + projection trainable after 3 head-only epochs | Same |
| Branches | Two 512 → 64 branches (B6-recipe initialization), fused to 128, dropout 0.5 | Same |
| **Final layer** | 128 → 5 totals (Softplus) | 128 → **total mass** (Softplus) + **share of each of 191 ingredients** (softmax); grams = mass × share; totals = sum of grams, grams × per-gram table |
| **Loss** | Absolute error on the 5 totals ÷ training means | Same **+ 0.1 × cross-entropy** between true and predicted ingredient shares |
| Training | AdamW (head 0.001, CLIP 0.00001), weight decay 0.001, batch 8 × 4 accumulation, 30 epochs, mixed precision, seeds 0, 1, 2, best development epoch | Same |

The ingredient list and per-gram table come from training dishes only. The new layer runs in float32 for a stable softmax, and its initial weights use a separate seeded generator so B11's random-number state (dropout, later draws) is unchanged.

## How to run (in the B11 environment)

1. Restore the B11 workspace as in [013 RUN.md](../013-b-clip-vitb16/RUN.md) (`prepare_workspace.py --destination <workspace>`), or use the existing one.
2. Copy [code/train_b13_composition.py](code/train_b13_composition.py) and the unchanged comparison dependency [code/train_ingredient_head.py](code/train_ingredient_head.py) to `<workspace>/B_nutrition_estimation/`. The scripts are archival source snapshots; run them from that restored layout. See [RUN.md](RUN.md) for the exact preparation and review commands.
3. Check it (no GPU needed): `python B_nutrition_estimation/train_b13_composition.py --self-test --metadata <nutrition5k>/metadata/dish_metadata_cafe1.csv`
4. Train with the same inputs, caches and settings as B11, into a fresh output folder:

```
CUDA_VISIBLE_DEVICES=0 python -u -B B_nutrition_estimation/train_b13_composition.py \
  --image-root <B11 input root> --artifact-root <B11 features root> \
  --clip-cache <B/16 cache> --reference-clip-cache <B/32 cache> \
  --metadata <nutrition5k>/metadata/dish_metadata_cafe1.csv \
  --output-root <fresh output folder> --batch-size 8 --accumulation-steps 4 \
  --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 \
  --epochs 30 --warmup-epochs 3 --seeds 0 1 2 --ingredient-weight 0.1
```

A one-epoch smoke run first is recommended (`--epochs 1 --warmup-epochs 0 --seeds 0`, separate output folder).

5. Copy back the small results (`metrics.json`, `training_log.csv`, `dev_predictions_seed*.csv`, `dev_ingredients_seed*.csv`, `ingredient_table.csv`) into `results/B13/` here. Checkpoints stay outside Git.
6. Compare with B11, seed by seed (paired plate-group bootstrap):

```
python B_nutrition_estimation/train_ingredient_head.py --compare experiments/017-b13-composition/results/B13 experiments/013-b-clip-vitb16/results/B11
```

## Checks and completed execution

- `--self-test` passes in this repository and in a restored B11 workspace: 191 ingredients; the per-gram table reproduces the training labels with error 0.0009; the head's loss decreases on a test batch.
- Inside the restored workspace, the script imports B11's `B11Model`, `PairedImages`, `predict` and seeded initialization; the new layer is included in the trained head parameters; outputs have shape 5 per dish, ingredient shares add up to 1.
- GPU training subsequently completed: three seeds × 30 epochs; all checkpoint reloads, head-only warmup checks, frozen-parameter checks and selected-update checks passed. The [retained record verifier](results/record_validation.json) also confirms matching B11 development IDs, groups, labels and feature hashes.

## What to report

Per seed and mean: normalized nutrient error, the five per-target errors (especially protein, carbohydrate and fat), best epoch, paired difference against B11 with 95% intervals, and the ingredient measures (right-ingredient share of the plate, heaviest ingredient correct). B13 selected epochs 26, 28 and 29. No extended-budget rerun was performed; the measured comparison retains the fixed 30-epoch budget for both methods.

## Setup

- Contributor: xychen5165 (design and script); run: YifeiDorthy (completed)
- Script: [code/train_b13_composition.py](code/train_b13_composition.py), fingerprint (LF line endings) recorded in `metrics.json` at run time
- Data: canonical `train.csv` (2,135) and `dev.csv` (538, 182 plate groups); test not used

## Measured results

| Seed | Best epoch | B13 normalized nutrient MAE | B13 − B11 | Paired 95% interval |
|---|---:|---:|---:|---|
| 0 | 26 | 0.2803 | +0.0026 | [-0.0122, +0.0186] |
| 1 | 28 | 0.2809 | +0.0030 | [-0.0097, +0.0164] |
| 2 | 29 | 0.2845 | +0.0065 | [-0.0077, +0.0216] |

Differences use the saved predictions and 1,000 paired plate-group bootstrap resamples; reported seed errors are rounded separately. B13 is numerically worse by about 1.46% relative on the three-run mean, with no reliable paired difference established. B11 remains the lower-error reference method. This is development evidence with checkpoint selection, not independent final-test evaluation.

[Full metrics](results/B13/metrics.json) · [training log](results/B13/training_log.csv) · [paired comparison](results/paired_vs_B11.json) · [commands, environment, warnings and provenance](results/RUN_NOTES.md). Raw images, crops, feature arrays and checkpoints remain on the server. The original run notes retain the pre-integration branch status; this README records the subsequent main integration.
