# 017 - B13: B11 with the ingredient-composition head

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: **Completed** (development set, 3 seeds; run by YifeiDorthy in the B11 environment).

**Result:** the ingredient-composition head does **not** improve B11. B13 scores **0.2819 ± 0.0023** against B11's **0.2778 ± 0.0002**; all three paired intervals include zero, so it is neither clearly better nor clearly worse. B11 remains the best single model.

## Question

Experiment [016](../016-ingredient-composition/README.md) showed, on frozen ViT-B/32 features, that predicting **total mass and each ingredient's share of the plate** and calculating the nutrients from Nutrition5k's per-gram table lowers the error compared with predicting the five totals directly (0.355 → 0.338). Does the same change help the best model, [B11](../013-b-clip-vitb16/README.md) (0.2778)?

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
2. Copy [code/train_b13_composition.py](code/train_b13_composition.py) and the comparison dependency [code/train_ingredient_head.py](code/train_ingredient_head.py) (archived copy) to `<workspace>/B_nutrition_estimation/`. [RUN.md](RUN.md) gives the exact preparation and review commands.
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

## Checks already done (no GPU)

- `--self-test` passes in this repository and in a restored B11 workspace: 191 ingredients; the per-gram table reproduces the training labels with error 0.0009; the head's loss decreases on a test batch.
- Inside the restored workspace, the script imports B11's `B11Model`, `PairedImages`, `predict` and seeded initialization; the new layer is included in the trained head parameters; outputs have shape 5 per dish, ingredient shares add up to 1.
- The GPU run (see Results) passed all checkpoint-reload, warmup, frozen-parameter and update checks.

## Results (development set, 538 dishes)

| Seed | Best epoch | B13 | B11 | B13 − B11 | Paired 95% interval |
|---|---|---|---|---|---|
| 0 | 26 | 0.2803 | 0.2776 | +0.003 | [−0.012, +0.019] |
| 1 | 28 | 0.2809 | 0.2779 | +0.003 | [−0.010, +0.016] |
| 2 | 29 | 0.2845 | 0.2780 | +0.007 | [−0.008, +0.022] |
| Mean | | **0.2819 ± 0.0023** | **0.2778 ± 0.0002** | +0.004 | |

Average error per target (mean of 3 seeds):

| | Mass | Energy | Protein | Carbohydrate | Fat |
|---|---|---|---|---|---|
| B13 | 41.1 g | 58.2 kcal | 5.19 g | 5.08 g | 4.50 g |
| B11 | 37.0 g | 57.3 kcal | 5.21 g | 4.90 g | 4.44 g |

Ingredient measures (seeds 0 / 1 / 2): right-ingredient share of the plate 44.5 / 45.6 / 44.4%; heaviest ingredient correct 59.0 / 56.2 / 55.9% (016 pilot on frozen features: 40% and 47%).

## Findings

- **No gain on the adaptive encoder.** The composition head helped on frozen features (016: 0.355 → 0.338) but not on B11. B11's trainable CLIP blocks likely learn what the food is from the totals alone, so the ingredient structure adds no new information.
- **Ingredients are recognized better than in the pilot** (heaviest ingredient 56–59% vs 47%), but this does not carry over to more accurate totals.
- **Mass error is higher** (41.1 vs 37.0 g); one possible reason is that the ingredient loss competes with the totals for the same two trainable CLIP blocks.
- The differences are within the epoch-to-epoch variation of the development score (0.28–0.31 in the last epochs).

## Run record

Review and reproduction commands are in [RUN.md](RUN.md) and the fixed settings in [protocol.json](protocol.json) (added by YifeiDorthy when integrating 017 into `main`, `ffcb913`). YifeiDorthy's full run notes are in [results/RUN_NOTES.md](results/RUN_NOTES.md): exact commands, timing (about 28 minutes on an RTX PRO 6000 Blackwell), environment, input hashes (identical to B11's features), checkpoint and parameter checks (all passed), the paired comparison ([results/paired_vs_B11.json](results/paired_vs_B11.json), reproduced by xychen5165 from the saved predictions), and one harmless side error in an inspection probe. Per-seed metrics, training log, predictions and top-five ingredients per dish are in [results/B13/](results/B13/). Checkpoints stay on the server. The test split was not read.

## Setup

- Contributor: xychen5165 (design and script); run: YifeiDorthy, 2026-11-30 (merged from branch `b13-results`)
- Script: [code/train_b13_composition.py](code/train_b13_composition.py), fingerprint (LF line endings) recorded in `metrics.json` at run time
- Data: canonical `train.csv` (2,135) and `dev.csv` (538, 182 plate groups); test not used
