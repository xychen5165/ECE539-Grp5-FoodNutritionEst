# 018 - Learning from before-and-after photos (pilot)

Status: Frozen-feature pilot completed (no gain). Adaptive-CLIP run (B14) planned: script written and checked without a GPU; to be run by YifeiDorthy in the B11 environment.

**Result:** using consecutive photos of the same plate as an extra training signal does not lower the error on frozen features. The best condition (S1, 0.3534) is within noise of the matched direct head (S0, 0.3550); no seed shows a clear difference.

## Question

Nutrition5k photographed most plates several times while food was added. Within such a pair the plate, bowl, lighting and earlier food are the same, and the labels say exactly what was added. Can the model learn from these differences what a given addition of food is worth?

In the training split, 1,911 of 2,135 dishes (89.5%) belong to a plate photographed more than once: 746 plates, 1,389 consecutive "before → after" pairs. Median food added per step: 75 g (quartiles 47–119 g). The pairs are a training signal only; prediction still uses one photo.

## Method

Same network, features and settings as experiment 016's direct head (P0): frozen CLIP ViT-B/32 features of the original photo, 512 → 128 (ReLU, dropout 0.5) → 5, AdamW, learning rate 0.001, weight decay 0.001, batch 32, 30 epochs, best development epoch, seeds 0, 1, 2. With all extra weights at 0 the script reproduces P0 exactly (0.3555 / 0.3558 / 0.3538). Each training step adds one batch of 32 training pairs when a pair term is on.

| Condition | Extra loss term | Weight |
|---|---|---|
| S0 direct | None (matched baseline) | — |
| S1, S2 difference | Predicted change (after − before) should match the true change, each target divided by its training mean | 0.3 / 1.0 |
| S3 order | Penalty when the "after" photo is predicted lower than the "before" photo | 1.0 |
| S4, S5 added ingredients | From the difference of the two photos' hidden features, predict which ingredients were added (softmax over 191 training ingredients, cross-entropy; d2l.ai chapter 4) | 0.1 / 0.3 |

## Results (development set, 538 dishes, mean of 3 seeds)

| Condition | Normalized nutrient error | Seeds 0 / 1 / 2 |
|---|---|---|
| S0 direct | 0.3550 | 0.3555 / 0.3558 / 0.3538 |
| S1 difference, 0.3 | 0.3534 | 0.3566 / 0.3523 / 0.3514 |
| S2 difference, 1.0 | 0.3574 | 0.3593 / 0.3577 / 0.3552 |
| S3 order, 1.0 | 0.3603 | 0.3613 / 0.3600 / 0.3597 |
| S4 added ingredients, 0.1 | 0.3559 | 0.3569 / 0.3576 / 0.3533 |
| S5 added ingredients, 0.3 | 0.3629 | 0.3629 / 0.3658 / 0.3599 |

### Checked pairs and longer jumps (S6, S7)

About 5% of neighbouring pairs are not clean additions. A pair is kept only if the photos are at most 120 s apart and every ingredient on the earlier plate is still on the later one (within 5% or 1 g); this uses only labels and capture times. S6 and S7 also sample plates evenly (then a random pair within the plate), so long sequences do not dominate, and use the two terms that did not hurt: change (0.3) and added ingredients (0.1). Pairs where nothing was added (under 1 g) train the change term only.

| Condition | Training pairs | Normalized nutrient error | Seeds 0 / 1 / 2 | Paired vs. S0, seeds 0 / 1 / 2 (95% interval) |
|---|---|---|---|---|
| S6 neighbouring, checked | 1,324 (1,317 with food added) | 0.3579 | 0.3580 / 0.3611 / 0.3546 | +0.003 [−0.009, +0.014] / +0.005 [−0.006, +0.016] / +0.001 [−0.011, +0.012] |
| S7 all jumps within a plate, checked | 2,885 (2,877 with food added) | 0.3540 | 0.3536 / 0.3560 / 0.3525 | −0.002 [−0.014, +0.010] / +0.000 [−0.009, +0.011] / −0.001 [−0.013, +0.012] |

### Pairs from calorie-lens's method (S8)

S8 uses the same settings as S7, but the pairs come from calorie-lens's own rule instead of ours ([B_nutrition_estimation/plate_sequences.py](../../B_nutrition_estimation/plate_sequences.py)). For each photo, look back 30 minutes for the photo it was built from: fewer ingredients, every ingredient carried over within 1 g, the most complete match wins. It runs on both cafeterias after calorie-lens's label fixes, and its groups are **identical to calorie-lens's published `group` column** (5,005 dishes, 2,346 groups); no link crosses our train/dev/test splits. Pairs are every earlier → later photo along a chain within the training split; identical re-scans are not used as pairs. The list is stored in `data/splits/train_sequence_pairs.csv`.

| | Our checked rule (S7) | calorie-lens rule (S8) |
|---|---|---|
| Training pairs (direct steps + longer jumps) | 2,885 | 2,312 (1,164 + 1,148), 503 chains |
| Pairs in both lists | 2,264 | 2,264 |
| Main differences | Allows more of an ingredient already on the plate; weights within 5% | Requires a new ingredient; weights within 1 g; finds the right earlier photo when plates were built in parallel; 74 pairs include a step over 120 s |
| Normalized nutrient error (seeds 0 / 1 / 2) | 0.3540 (0.3536 / 0.3560 / 0.3525) | 0.3560 (0.3606 / 0.3555 / 0.3518) |
| Paired vs. S0 (95% interval) | all include zero | +0.005 [−0.007, +0.017] / −0.000 [−0.011, +0.010] / −0.002 [−0.013, +0.009] |

As expected on frozen features, the pair source does not change the result. The calorie-lens pairs are used for the adaptive run because the method is published, tested and stricter.

Training pairs, all neighbouring: median 33 s apart; 60 more than 120 s apart; 22 with an earlier ingredient missing or lighter; 19 lighter after. Longer jumps (first → third photo and so on) are kept only if every step between them is clean.

Paired comparison, S1 minus S0 (plate-group bootstrap, 95% interval): seed 0 +0.001 [−0.009, +0.012], seed 1 −0.004 [−0.015, +0.008], seed 2 −0.002 [−0.012, +0.008].

**Development pairs** (356 consecutive pairs, seed 0): the true "after" plate is lighter in 0.8% of pairs (noisy data), but S0 predicts it lighter in 10.3% (mean of 3 seeds). The pair terms reduce this only slightly (9.2–11.1%). The error of the predicted change in mass stays at about 19% of a typical dish in every condition, so training on the pairs did not teach the model to judge added food better on new plates.

## Findings

- **No gain on frozen features.** All differences are within noise; stronger pair terms make the totals slightly worse. Removing unclean pairs, adding longer jumps (S6, S7) or using calorie-lens's pairing (S8) does not change this.
- **Likely reason:** the frozen CLIP features are fixed, so a small network on top cannot learn to notice a 75 g addition. It fits the training pairs without generalizing. The idea needs an encoder that can change what it looks at, as in 013.
- **Useful diagnostic:** the direct model often contradicts itself on the same plate (10% of pairs predicted lighter after food was added).

## Limitations

- Pilot on frozen ViT-B/32 features of the original photos, not on 013's adaptive ViT-B/16 with crops; the result there may differ (016 helped on frozen features but not on 013).
- Weights were tried at two values each and chosen on the development set.

## Adaptive CLIP (B14): planned

The pilot cannot show whether the idea works, because frozen features cannot learn to notice what changed. B14 repeats S8 (calorie-lens pairs) on 013's model (B11), where CLIP's last two blocks adapt and the pair losses can change what CLIP attends to.

| | B11 (013) | B14 |
|---|---|---|
| Model, inputs, final layer, settings, seeds | ViT-B/16, original + crop, two trainable blocks after 3 head-only epochs | Same (imported unchanged from B11's code) |
| Training pairs | — | Every step also takes 8 pairs from `data/splits/train_sequence_pairs.csv` (calorie-lens method, all jumps along a chain, chains sampled evenly): 2,312 pairs, 503 chains |
| Loss | Absolute error on the 5 totals ÷ training means | Same **+ 0.3 × change + 0.1 × added ingredients** |
| Prediction | One photo | One photo (the added-ingredient layer is used only in training) |

The added-ingredient layer reads B11's fused 128 features (the input of its final layer) through a hook, so B11's model is not modified. Each step processes 8 dishes plus 16 pair photos, so training takes about 2–3 times as long as B11 (roughly 1–1.5 hours for 3 seeds on the B11 GPU).

### How to run (in the B11 environment)

1. Use a fresh copy of the B11 workspace (as for 017: `git worktree add --detach <new folder> HEAD` inside the B11 source) so existing files stay unchanged.
2. Copy [code/train_b14_sequence_pairs.py](code/train_b14_sequence_pairs.py) to `<workspace>/B_nutrition_estimation/`.
3. Check it (no GPU needed): `python B_nutrition_estimation/train_b14_sequence_pairs.py --self-test --metadata <nutrition5k>/metadata/dish_metadata_cafe1.csv --pairs <this repository>/data/splits/train_sequence_pairs.csv`. Expected: 2,312 pairs, all with food added, 503 chains, 191 ingredients, both pair losses decreasing, pair file SHA-256 `1bffefc4154216adababcecbfffd252834dd020af1681f3c19c420830aa408b8`.
4. Smoke run: the command below with `--epochs 1 --warmup-epochs 0 --seeds 0` and a separate output folder.
5. Full run, same inputs, caches and settings as B11, fresh output folder:

```
CUDA_VISIBLE_DEVICES=0 python -u -B B_nutrition_estimation/train_b14_sequence_pairs.py \
  --image-root <B11 input root> --artifact-root <B11 features root> \
  --clip-cache <B/16 cache> --reference-clip-cache <B/32 cache> \
  --metadata <nutrition5k>/metadata/dish_metadata_cafe1.csv \
  --pairs <this repository>/data/splits/train_sequence_pairs.csv \
  --output-root <fresh output folder> --batch-size 8 --accumulation-steps 4 \
  --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 \
  --epochs 30 --warmup-epochs 3 --seeds 0 1 2 --difference-weight 0.3 --added-weight 0.1
```

6. Copy back the small results (`metrics.json`, `training_log.csv`, `dev_predictions_seed*.csv`, `pairs.csv`) into `results/B14/` here. Checkpoints stay outside Git.
7. Compare with B11, seed by seed:

```
python B_nutrition_estimation/train_ingredient_head.py --compare experiments/018-sequential-differences/results/B14 experiments/013-b-clip-vitb16/results/B11
```

Checks done without a GPU: the self-test passes with the calorie-lens pair list; with 013's stored `B11Model` and a small stand-in for CLIP, the hook passes the fused features of both photos (8 × 128 for 4 pairs), and one step updates CLIP, B11's final layer and the added-ingredient layer. Not checked: the GPU run itself.

## Setup

- Contributor: xychen5165; 2026-12-01 (America/Chicago)
- Adaptive-CLIP script: [code/train_b14_sequence_pairs.py](code/train_b14_sequence_pairs.py) (self-contained apart from B11's training module; run: YifeiDorthy, pending)
- Pilot code: [B_nutrition_estimation/train_sequence_pairs.py](../../B_nutrition_estimation/train_sequence_pairs.py) (imports the ingredient table and paired comparison from `train_ingredient_head.py`), scored with [src/evaluate.py](../../src/evaluate.py)
- Features: `clip_vitb32_original.npz` (fingerprint `49225c72281ef059`, from experiment 002). Ingredient grams: Nutrition5k `dish_metadata_cafe1.csv`
- Data: `train.csv` (2,135 dishes, 1,389 pairs) and `dev.csv` (538 dishes, 182 plate groups, 356 pairs). The test split is not used.
- Environment: laptop processor, [requirements.txt](../../requirements.txt), about one minute per condition (3 seeds)

Commands:
```
python B_nutrition_estimation/train_sequence_pairs.py --name 018-sequential-differences/S0-direct
python B_nutrition_estimation/train_sequence_pairs.py --difference-weight 0.3 --name 018-sequential-differences/S1-difference-w0.3
python B_nutrition_estimation/train_sequence_pairs.py --difference-weight 1 --name 018-sequential-differences/S2-difference-w1
python B_nutrition_estimation/train_sequence_pairs.py --order-weight 1 --name 018-sequential-differences/S3-order-w1
python B_nutrition_estimation/train_sequence_pairs.py --added-weight 0.1 --name 018-sequential-differences/S4-added-w0.1
python B_nutrition_estimation/train_sequence_pairs.py --added-weight 0.3 --name 018-sequential-differences/S5-added-w0.3
python B_nutrition_estimation/train_sequence_pairs.py --compare experiments/018-sequential-differences/S1-difference-w0.3 experiments/018-sequential-differences/S0-direct
python B_nutrition_estimation/train_sequence_pairs.py --jumps short --plate-balanced --difference-weight 0.3 --added-weight 0.1 --name 018-sequential-differences/S6-short-checked
python B_nutrition_estimation/train_sequence_pairs.py --jumps all --plate-balanced --difference-weight 0.3 --added-weight 0.1 --name 018-sequential-differences/S7-all-jumps-checked
python B_nutrition_estimation/plate_sequences.py
python B_nutrition_estimation/train_sequence_pairs.py --jumps calorie-lens --plate-balanced --difference-weight 0.3 --added-weight 0.1 --name 018-sequential-differences/S8-calorie-lens-pairs
```

## Evidence

Each condition folder has `metrics.json` (settings, per-seed metrics and development-pair diagnostics), `training_log.csv` (each loss part per epoch) and `dev_predictions_seed<N>.csv`. Checkpoints stay local and are not in Git.
