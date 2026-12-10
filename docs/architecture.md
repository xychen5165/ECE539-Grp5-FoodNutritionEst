# Final B18 architecture and evaluation

The final system connects **A → B18 with food review → C → D** in [Final_results_with_Pipeline_demo.ipynb](../final/Final_results_with_Pipeline_demo.ipynb). B18 is the selected nutrition model. B11 supplies the experimental baseline and the fallback for an explicit skip of food review. This document describes the implemented notebook and recorded experiments, replacing the November proposal's frozen-SAM, frozen-ViT-B/32 plan.

## User flow and component handoffs

The default notebook runs a bundled photo with predefined food additions. For a custom photo, the user sets `CUSTOM_IMAGE_PATH`, reruns Setup and Part 3, then adds missing food names or IDs, confirms the current list, or enters `/skip` for B11. The review interface adds foods; it does not remove incorrect automatic suggestions.

| Handoff | Data passed |
|---|---|
| Photo → A | Original RGB image |
| A → B18 | Original RGB plus a natural crop from the predicted food-mask bounding box, expanded by 10% |
| B18 → review → C | Selected whole-plate mass, energy, protein, carbohydrate, and fat estimates; review mode and additions |
| C → D | Daily nutrient totals, targets/ranges, remaining needs, incomplete-log state, and normalized dated menu |
| D → user | Ranked foods and portions, projected totals, score components, warnings, and feasibility status |

The notebook uses configured demo targets, breakfast, and consumed fraction. The component packages also expose profile-based targets and confirmed recommendation logging; the notebook is not a complete profile-entry application.

## A — Neural food segmentation

[SAM ViT-B](https://arxiv.org/abs/2304.02643) uses a team-fine-tuned mask decoder with frozen image and prompt encoders. The selected method uses no external point, box, or mask prompts. Its learned no-mask embedding remains part of SAM.

The runtime returns a binary food mask. Part 3 takes its bounding box, expands each side by 10% of the box dimension within the image boundary, and crops the original RGB pixels. It rejects empty or full masks. B18 receives both the original and cropped images; the final notebook does not use the earlier grey-background masked image as B18's second view.

This retains the whole-plate context while giving the nutrition model a closer food view. Segmentation errors can still change the crop or retain neighbouring food. Crop coverage and ingredient-level mask accuracy are distinct: a correct bounding box does not establish a perfect mask.

Training uses 454 annotated training dishes and 103 development dishes, excluding test and test-linked plates. The decoder is trained with BCE plus soft Dice, AdamW learning rate 1e-4, weight decay 0.01, accumulation 4, gradient clipping 1.0, seed 539, up to 12 epochs, and early-stopping patience 4. Development IoU selects the checkpoint; the selected no-prompt run chose epoch 12. The recorded mean development IoU is 0.9717. This is segmentation evidence, not a measured downstream nutrition improvement.

Evidence: [A implementation and setup](../A_food_segmentation/README.md), [four-method comparison and training records](../A_food_segmentation/method_comparison/COMPARISON.md), [annotation source](https://doi.org/10.3389/fnut.2026.1927530).

## B18 — Neural nutrition estimation with food review

### Representation and prediction

B18 builds on B11's adapted [CLIP](https://arxiv.org/abs/2103.00020) ViT-B/16 encoder. Each view is padded to a square using the established CLIP-mean background and transformed by the model preprocessing. Checkpoint normalization buffers standardize the 512-dimensional view features. Separate 512→64 linear/ReLU branches are concatenated into 128 dimensions, followed by dropout 0.5 during training.

The B18 head predicts a positive total mass and logits for ingredient shares. A masked softmax distributes that mass over allowed ingredients:

- ingredient grams = predicted mass × allowed ingredient share;
- energy, protein, carbohydrate, and fat = ingredient grams multiplied by the training-derived per-gram nutrient table.

The vocabulary contains 191 training ingredients. Ingredients treated as hidden, such as oils and seasonings, follow the keyword rule saved with the checkpoint. A presence classifier proposes visible foods using probability threshold 0.3, retaining at least one visible proposal. User additions expand the allowed list. Total mass is independent of list membership; changing the list changes composition.

The Part 3 demo generates proposals over the vocabulary without a simulated menu restriction, uses seed 0, and performs its model forward passes in FP32. It accepts configured additions for the bundled photo and interactive additions for a custom photo. It does not use depth, measured mass, or nutrient labels as photo-inference inputs.

If the user explicitly skips review, B11 seed 0 predicts the five totals directly from the same original/crop pair. B11's nutrient output is then used by C/D, and the output labels identify the fallback. B11 is not the default final model.

### Team training and matched comparison

The [archived B18 training script](../experiments/024-tapped-foods-gpu/code/train_b18_tapped.py) and [executed run record](../experiments/024-tapped-foods-gpu/results/RUN_NOTES_B18.md) document the recipe:

| Setting | Recorded B18 recipe |
|---|---|
| Training / development | 2,135 / 538 dishes; common formal split manifests |
| Inputs | Same original RGBs and fixed natural predicted-mask crops as B11 |
| Optimizer | AdamW; head learning rate 0.001; selected CLIP learning rate 0.00001; weight decay 0.001 |
| Batch / schedule | Batch 8, accumulation 4; 30 epochs; first 3 epochs head-only |
| Updated parameters | Branches and B18 heads; CLIP blocks 10/11, post-LN, and projection after warmup |
| Frozen / unused parameters | Remaining CLIP parameters stay frozen; B11's original final layer is unused by B18 |
| Loss | Training-mean-normalized total-target L1 + 0.1 × ingredient-share cross-entropy + presence BCE |
| Presence gradient | Receives detached fused features, so its loss does not update the shared representation |
| Seeds / selection | 0, 1, 2; best checkpoint per seed by correct-visible-food-list (tapped) development score, epochs 19 / 23 / 23 |

Vocabulary, nutrient table, and target scales are fitted on training dishes. The recorded B18 script also reads/verifies the shared depth artifact for its common experiment setup, but B18's neural model has no depth input. B19 is a separate depth experiment and is not the final deployed choice.

B11 and B18 share the input pairs, split, encoder adaptation recipe, and training budget. The technical change is the list-constrained composition output and its auxiliary objectives. Correct lists/additions supply additional user information, so these comparisons must state their list conditions.

### Development metrics and result conditions

For each seed, the normalized nutrient score is the mean of the four nutrient MAEs divided by their respective training means. Mass MAE is reported separately. Three-seed summaries average individual-seed scores; they are not prediction ensembles or per-dish percentage errors.

| Condition | Historical 3-seed score, mean ± sample SD | Information available |
|---|---|---|
| B11 | 0.2778 ± 0.0002 | Original and crop; no food-list input |
| B18 auto | 0.5153 ± 0.0138 | Model proposals constrained by a simulated 65-item menu |
| B18 auto-adds | 0.2555 ± 0.0013 | Same proposals plus missed true visible ingredients |
| B18 tapped | 0.2365 ± 0.0043 | Correct visible-food list |

The simulated menus include the true dish ingredients and distractors. Additions and tapped lists come from annotations to simulate users. They are not observed real-user reviews or actual Gordon menus. The historical run also evaluates menu-only and all-ingredient conditions; see its complete tables.

Paired plate-group bootstrap uses matched dish IDs, seed-matched predictions, 1,000 resamples, and RNG seed 0. All three auto-adds-versus-B11 95% intervals include zero, despite a lower mean. All tapped intervals are below zero under the correct-list condition. Automatic lists are worse than B11 and find only about one quarter of visible foods. The list cannot allocate mass to omitted foods, explaining a major composition failure mode. Mass MAE is 37.101 g for B18 versus 37.011 g for B11; the list-related gain concerns nutrients rather than mass.

The saved Colab execution reports auto-adds 0.2556, compared with historical 0.2555. Keep these run-specific values separately labelled. Part 2 reruns B18 when its bundle is available and otherwise labels stored references. Its B11 comparison is a stored historical reference, not a fresh B11 batch evaluation. Nutrition5k paper test values have different views/splits and are external context, not a matched improvement claim.

## C — Confirmed daily tracking and menu access

[Component C](../C_daily_tracking/README.md) stores intake in a caller-selected SQLite database. Whole-plate nutrient estimates and a confirmed consumption fraction enter one record; aggregation applies the fraction once. Reusing an entry ID replaces the record, allowing corrections without double-counting. Day boundaries use America/Chicago.

The package supports sourced, editable profile-based reference targets; details and citations are in the component README and [references](references.md). Part 3 instead constructs targets directly from `DEMO_TARGETS`. Missing nutrient values produce known subtotals and an incomplete-log state.

The menu client fetches a selected Gordon date and meal, caches timestamped responses, normalizes kcal/g fields, and marks incomplete foods. Part 3 uses a saved menu snapshot when available, otherwise the live menu for its configured date/meal.

## D — Constrained menu combination ranking

[Component D](../D_meal_planning/README.md) enumerates one to three distinct eligible menu foods at 0.5, 1, or 1.5 servings. Foods need complete energy, protein, carbohydrate, and fat values. Exclusions and an optional projected-energy ceiling filter candidates.

Joint ranking equally weights normalized energy-target deviation, protein shortfall, and carbohydrate/fat distance from their ranges. Range penalties are zero inside the range; ties prefer fewer foods. A protein-only baseline ranks the same feasible candidates. Outputs include portions, projected daily totals, score components, warnings, and `ok`, `already_met`, or `infeasible` status.

Recommendations enter the intake ledger only through subsequent confirmation. Part 3 logs the reviewed photo meal and shows recommendations; it does not automatically record those recommendations as eaten.

## Demonstrated interaction and saved outputs

The saved notebook run proposes scrambled eggs for the bundled image, adds bacon and wheat bread, and uses B18 for the downstream prediction. With the example 500 kcal breakfast and 0.75 consumed fraction, C reports 823.33 kcal consumed and 1,176.67 kcal remaining against its 2,000 kcal target. D uses the configured Gordon dinner menu and returns status `ok`.

This traces an executed handoff across two neural stages and two downstream components. It is one demonstration, not a measured recommendation-quality benchmark. Food-list errors alter nutrient estimates, which alter C's remaining needs and D's ranking inputs. Menu completeness, target choices, and consumed fractions also affect the final output. [C/D integration tests](../tests/test_cd_integration.py) check interface behavior, including incomplete-log propagation; they do not measure population-level recommendation quality.

Each Part 3 run writes a unique directory under `ASSETS_DIR/runs/` with original/mask/crop images, intake database, normalized menu, recommendations, and pipeline summary.

## Splits, reproduction, and limits

The [formal split guide](../data/splits/README.md) records 2,135 train / 538 dev / 506 held-out test dishes, grouped into 746 / 182 / 204 inferred physical plates. Test-linked training candidates are excluded. Grouping is inferred and can miss repeat plates. A uses the annotated subset within the approved train/dev partitions.

Development data supported model selection and the historical comparisons above. [Experiment 026](../experiments/026-b18-system-evaluation/README.md) replays the saved predictions on all 538 development dishes through C/D. [Experiment 027](../experiments/027-heldout-test/README.md) then evaluates all 506 formal test dishes with development-selected weights and the protocol fixed before test prediction. Test normalized nutrient MAE is 0.2799 for B11 and 0.2627 for B18 with simulated additions; the paired interval includes zero. Under the same fixed menu and synthetic intake context, true final joint deviation is 0.00992 versus 0.01015, and true calorie-ceiling violations are 1.58% versus 2.90%. Improved downstream planning was not established.

The [four-photo Gordon case](../experiments/028-photo-distance-angle/README.md), also included in main, examines capture consistency for one unchanged plate. It exposes framing-sensitive mass estimates and retained false proposals. No measured nutrient ground truth was collected, so these are prediction-consistency observations rather than accuracy results.

For inference, follow the [root setup instructions](../README.md#setup--run). Setup downloads shared Drive assets, SAM/CLIP base weights, and source pinned to `3ed9ad1fc448d85e4e648ea4ee8066c42955892e`. It checks the configured B18 and base-model hashes. The notebook pins OpenCLIP 2.24.0, timm 1.0.27, and SAM source; the Colab PyTorch environment is not fully pinned. Internet access and shared-asset access are required. Saved outputs can be viewed without rerunning.

Part 2 reruns the B18 development conditions and shows B11 as a stored reference. Part 4 recomputes B11/B18 test predictions from prepared RGB images and fixed SAM crops, then repeats C/D replay; it does not rerun SAM. Experiment 027 also provides full SAM preprocessing commands and a CPU-only verifier for saved results.

Current reusable B18/B11 inference is in [b18_runtime.py](../B_nutrition_estimation/b18_runtime.py). For earlier feature extraction and training commands, restore the pre-cleanup workspace using [legacy-b](../experiments/legacy-b/README.md), then follow the selected experiment's recorded environment and run guide. Experiments 026–028 run directly from the current repository root. Preserve original experimental records and identify the repository version, checkpoint, list condition, and execution environment used for any reported result.

The evidence supports an executed B18-assisted nutrition-and-planning pipeline, conditional development gains with correct food information, and a completed fixed-model test evaluation. The primary assisted B18 comparison remains uncertain on development and test. Fully automatic recognition, weighed Gordon-photo accuracy, real-user benefit, and an improvement in final recommendations remain unestablished. Repeated development selection, inferred plate groups, simulated review, and one synthetic planning context limit generalization. Further changes chosen using the test outcomes require a new independent evaluation.
