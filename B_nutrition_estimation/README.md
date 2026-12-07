# B — Nutrition estimation

**B18 is the final nutrition model**, integrated in the [final notebook](../final/Final_results_with_Pipeline_demo.ipynb). B11 is the matched experimental baseline and the explicit fallback when food review is skipped. Earlier frozen-feature scripts remain available for their recorded experiments.

## Final B18 interface

| Input or output | Implemented behavior |
|---|---|
| Image inputs | Original RGB and a natural crop around A's predicted food mask, with a 10% margin |
| Visual representation | CLIP ViT-B/16; separate 512→64 linear/ReLU branches for the two views, concatenated into 128 dimensions |
| Food review | Visible-food suggestions plus confirmed user additions; hidden-type candidates follow the checkpoint-compatible keyword rule |
| Prediction | Positive total mass and ingredient shares; ingredient grams = mass × share; nutrients come from grams × the training-derived per-gram table |
| Output to C | Whole-plate mass (g), energy (kcal), protein (g), carbohydrate (g), and fat (g), with the selected prediction mode |

The vocabulary contains 191 training ingredients. The mass prediction is independent of food-list membership. Omitting a food prevents the composition output from assigning grams to it, which can affect nutrient estimates even when total mass is unchanged.

Part 3 uses **B18 seed 0** in FP32 and suggests foods over the vocabulary without a simulated menu. It accepts predefined additions for the bundled photo or interactive additions for a custom photo. Enter confirms the list; `/skip` uses B11 seed 0. The current review adds missing foods but does not remove incorrect suggestions. Neither B18 nor its B11 fallback uses depth as an image-inference input.

For inference setup, checkpoint access, and custom-photo instructions, use the [root README](../README.md#setup--run) and [final deliverable guide](../final/README.md).

## Team training

The final B18 recipe builds on B11's original/crop encoder and branches:

- AdamW, head learning rate 0.001, selected-CLIP learning rate 0.00001, weight decay 0.001, dropout 0.5.
- Batch size 8 with four accumulation steps, 30 epochs, seeds 0/1/2, and three head-only warmup epochs.
- After warmup, CLIP blocks 10/11, post-LN, and projection are trainable; remaining visual parameters stay frozen. B18's branches and new heads are trained; B11's original final layer is unused.
- Loss = normalized five-target L1 + 0.1 × ingredient-share cross-entropy + food-presence BCE. The presence classifier receives detached fused features.
- Vocabulary, per-gram nutrient table, feature normalization, and target scales are fitted on training data. Checkpoints are selected by tapped development score.

See the [archived B18 script](../experiments/024-tapped-foods-gpu/code/train_b18_tapped.py), [combined source setup and exact commands](../experiments/024-tapped-foods-gpu/results/RUN_NOTES.md), and [B18 training record](../experiments/024-tapped-foods-gpu/results/RUN_NOTES_B18.md). GPU training used a restored historical B11 source workspace with the B18 script copied into its component package. Follow that recorded source setup; the archived script's imports are not all available directly in the current root package. The common experiment script also reads/verifies a depth artifact, although B18's model does not use depth.

## Development evaluation

The [formal split](../data/splits/README.md) has 2,135 training, 538 development, and 506 held-out test dishes. The following historical results are development-only:

| Model / list condition | Normalized nutrient MAE, 3-seed mean ± SD |
|---|---|
| B11 — no food-list input | 0.2778 ± 0.0002 |
| B18 auto — model proposals within a simulated menu | 0.5153 ± 0.0138 |
| B18 auto-adds — proposals plus simulated user additions | 0.2555 ± 0.0013 |
| B18 tapped — correct visible-food list | 0.2365 ± 0.0043 |

The score averages energy, protein, carbohydrate, and fat MAEs divided by their respective training means. Mass MAE is separate. This is not per-dish percentage error or accuracy. Three-seed summaries average model scores; the demo uses one seed and does not ensemble predictions.

The batch 65-item menus are simulated and contain the dish ingredients. Additions/tapped lists use annotations to simulate user information. The unrestricted single-photo proposal path is a different condition. Auto-adds has a lower point estimate than B11, but all three paired 95% intervals include zero. Tapped improvement depends on a correct list; automatic proposals alone perform worse than B11. No final-test or Gordon-photo accuracy is established.

## Earlier methods and retained scripts

These scripts document earlier experiments and are not the complete final B18 implementation:

| Script / record | Purpose |
|---|---|
| [baseline_median.py](baseline_median.py), [001](../experiments/001-median-baseline/README.md) | Training-median constant baseline |
| [extract_clip_features.py](extract_clip_features.py) | Frozen ViT-B/32 feature extraction for early original/masked-image experiments |
| [train_head.py](train_head.py), [002](../experiments/002-clip-head-original/README.md), [003](../experiments/003-regularization/README.md) | Early regression heads and regularization |
| [train_ingredient_head.py](train_ingredient_head.py), [016](../experiments/016-ingredient-composition/README.md) | Frozen-feature composition pilot |
| [017](../experiments/017-b13-composition/README.md) | Completed B13 composition-on-B11 experiment |
| [013](../experiments/013-b-clip-vitb16/README.md) | Adapted ViT-B/16 B11 baseline |
| [024](../experiments/024-tapped-foods-gpu/README.md) | B18/B19 food-list experiments and retained results |

### CLIP features

For the early feature extractor, the original photo path is `<nutrition5k>/imagery/realsense_overhead/<dish_id>/rgb.png`. It pads to a square, resizes to 224×224, and writes 512-dimensional frozen ViT-B/32 features outside Git. Run `python B_nutrition_estimation/extract_clip_features.py`; the `--image-dir` and `--name` options support the corresponding historical input comparisons.

Shared preparation/evaluation code lives in [src](../src/README.md); frozen experimental source snapshots and run records live in [experiments](../experiments/README.md). Keep shared split manifests consistent and large datasets/checkpoints outside Git.
