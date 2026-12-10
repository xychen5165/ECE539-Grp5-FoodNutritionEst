# Final B18 results and pipeline demo

[Final_results_with_Pipeline_demo.ipynb](Final_results_with_Pipeline_demo.ipynb) is the integrated demonstration. It uses **A → B18 with food review → C → D**. B11 is the experimental baseline and the fallback when the user explicitly skips food review.

## View or run

The notebook includes saved training plots, development evaluation tables, a completed pipeline example, and independent-test tables and a comparison chart. Open it to inspect those outputs without executing code.

**[Open in Google Colab](https://colab.research.google.com/github/xychen5165/ECE539-Grp5-FoodNutritionEst/blob/main/final/Final_results_with_Pipeline_demo.ipynb)**

1. Save a copy to your Drive and connect to a GPU runtime; T4 is recommended.
2. Run **Setup & Auto-Fetch**, then Parts 1–3 for training curves, development evaluation, and the photo-to-menu demo. Run Part 4 for independent-test inference and C/D replay. Run all is supported for the default GPU configuration. If Colab disables automatic execution of multiple cells, use each cell's play button or Shift+Enter.
3. Setup installs inference dependencies, downloads the shared assets and SAM/CLIP base weights, and retrieves source pinned to `3ed9ad1fc448d85e4e648ea4ee8066c42955892e`. Internet and [shared Drive asset access](https://drive.google.com/drive/folders/1hLvzQw2h0uXg5mgshqAopj_o76ACAHY5?usp=drive_link) are required. The notebook checks configured checkpoint hashes.
4. Follow the [root run instructions](../README.md#setup--run) for the backup notebook and additional setup details. Parts 1–3 support slower CPU inference; Part 4 requires a CUDA GPU. Training is recorded separately; running this notebook does not retrain models.

| Part | Behavior |
|---|---|
| 1 — Training curves | Displays saved B18 training and development logs with B11 references |
| 2 — Development evaluation | Runs the three B18 seeds if the development bundle is available; otherwise labels historical reference metrics. B11 and paper values are stored references |
| 3 — Pipeline demo | Runs segmentation, B18 food review or B11 fallback, confirmed intake tracking, and Gordon recommendations |
| 4 — Independent-test evaluation | Recomputes B11/B18 predictions for 506 test dishes from prepared RGB images and fixed SAM crops, averages three separate seed metrics, and runs the frozen C/D replay with tables, paired intervals, and a comparison chart |

## Independent-test reproduction (Part 4)

1. Run Setup on a CUDA GPU. Part 4 uses the same fixed 506-dish / 204-plate-group test split and development-selected checkpoints as [experiment 027](../experiments/027-heldout-test/README.md).
2. Make [test_eval_bundle.zip](https://drive.google.com/file/d/1xiXUv--9zMdyo1dDm45v-yPfjJhVO0uK/view) accessible to the runtime. Both test and development bundles are in the shared weights folder. Part 4 locates a local ZIP or downloads it automatically; if Drive access is restricted, upload it to `/content/test_eval_bundle.zip`. No path entry is required. Subsequent runs reuse `ASSETS_DIR/heldout_test/test_inputs/`.
3. Run Part 4. It checks the prepared RGB images, fixed SAM crops, labels, and selected checkpoints, then computes fresh B11/B18 predictions for seeds 0, 1, and 2. The ZIP contains no saved predictions or report metrics. This step does not train models, select checkpoints, or rerun SAM segmentation. The primary B18 condition uses simulated menu65 suggestions plus annotation-derived additions, retaining incorrect suggestions.
4. Follow the loading and inference progress bars. Outputs include this run's nutrient MAE table, paired confidence intervals, B11/B18 chart, and the C/D replay under the fixed December 6 dinner menu and synthetic intake profile. The notebook already includes a completed December 9 GPU run's tables and chart; rerunning the cell computes new predictions and replaces that saved output.

For fresh SAM preprocessing as well as model inference, follow experiment 027's full GPU reproduction commands. Its CPU verifier reconstructs metrics from stored predictions and does not rerun model inference.

## Demo configuration

Part 3 uses **B18 seed 0**, not an ensemble. The default photo uses predefined additions of wheat bread and bacon, so execution does not pause for input. To test a custom photo:

1. Upload the image to Colab and set `CUSTOM_IMAGE_PATH` in Setup to its path, for example `"/content/my_meal.jpg"`.
2. Rerun Setup and Part 3. Custom-photo mode clears the bundled additions and enables review.
3. Enter missing food names or 1-based vocabulary IDs separated by commas. Enter confirms the current list; `/skip` selects B11 seed 0. The review supports additions, not deletion of automatic suggestions.
4. Check `DEMO_TARGETS`, `CONSUMED_FRACTION`, and `ADD_DEMO_BREAKFAST`. These are demonstration settings.

The default menu date is December 6, 2026, with dinner selected. Part 3 uses a saved menu snapshot when available; otherwise it requests the live menu for `DEMO_DATE` and `MENU_MEAL`. These settings can be changed in Setup.

## Results and interpretation

The historical development scores are B11 0.2778, B18 auto 0.5153, B18 auto-adds 0.2555, and B18 tapped 0.2365. They average the scores of separately evaluated seeds 0, 1, and 2, rather than averaging their predictions. The saved Colab execution reports auto-adds 0.2556; keep it distinct from the historical run.

Batch auto/auto-adds use simulated 65-item menus containing the true ingredients. Additions and tapped lists simulate user input from annotations. The single-photo demo proposes over the vocabulary without that menu restriction. The batch scores therefore do not measure unrestricted demo or Gordon-photo accuracy. Auto-adds has a lower point estimate than B11, but all three paired 95% intervals include zero.

The formal split has 2,135 training, 538 development, and 506 held-out test dishes. Part 2 reports development results; Part 4 separately reports independent-test results. The separate [experiment 027 final evaluation](../experiments/027-heldout-test/README.md), completed December 8 with fixed development-selected weights, reports test scores of 0.2799 for B11 and 0.2627 for B18 + simulated additions. Its paired interval includes zero, and improved downstream planning was not established. Part 4 now reruns fixed-checkpoint inference from prepared RGB images and SAM crops, followed by the same C/D replay; the saved December 9 execution reports the same headline values. Saved predictions also support fast CPU metric verification, with full SAM preprocessing available through experiment 027's separate GPU commands. No model was retrained. Nutrition5k paper test values are external context, not a matched baseline.

The separate [same-meal photo distance and viewpoint case](../experiments/028-photo-distance-angle/README.md) is also included in main, with four photos, SAM masks, predictions, figures, and verification. It studies consistency for one unchanged plate without nutrient ground truth; it is not an additional test-accuracy benchmark or another notebook part.

Evidence and details:

- [Final architecture, training recipe, and component interfaces](../docs/architecture.md)
- [B18/B19 experiment overview](../experiments/024-tapped-foods-gpu/README.md)
- [B18 training and comparison record](../experiments/024-tapped-foods-gpu/results/RUN_NOTES_B18.md)
- [Split manifests and grouping](../data/splits/README.md)

## Saved run artifacts

Each Part 3 execution creates a unique directory under `ASSETS_DIR/runs/` containing `original.png`, `food_mask.png`, `crop.png`, `intake.sqlite3`, `pipeline_summary.json`, `menu.json`, and `recommendations.json`. Export those artifacts if they are needed after a Colab session ends.

Each Part 4 execution writes fresh predictions, metrics, paired comparisons, a chart, replay results, and verification logs to a new directory under `ASSETS_DIR/heldout_test/cached_input_runs/`.

The saved notebook demonstrates an executed handoff through the pipeline. It does not establish recommendation-quality improvements or clinical benefit. Keep raw datasets, private profiles/logs, and large external checkpoints outside the public repository.
