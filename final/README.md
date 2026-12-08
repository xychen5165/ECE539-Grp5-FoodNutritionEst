# Final B18 results and pipeline demo

[Final_results_with_Pipeline_demo.ipynb](Final_results_with_Pipeline_demo.ipynb) is the integrated demonstration. It uses **A → B18 with food review → C → D**. B11 is the experimental baseline and the fallback when the user explicitly skips food review.

## View or run

The notebook includes saved training plots, development evaluation tables, and a completed pipeline example. Open it to inspect those outputs without executing code.

**[Open in Google Colab](https://colab.research.google.com/github/xychen5165/ECE539-Grp5-FoodNutritionEst/blob/main/final/Final_results_with_Pipeline_demo.ipynb)**

1. Save a copy to your Drive and connect to a GPU runtime; T4 is recommended.
2. Run **Setup & Auto-Fetch**, then Parts 1, 2, and 3 in order. Run all is supported for the default configuration. If Colab disables automatic execution of multiple cells, use each cell's play button or Shift+Enter.
3. Setup installs inference dependencies, downloads the shared assets and SAM/CLIP base weights, and retrieves source pinned to `3ed9ad1fc448d85e4e648ea4ee8066c42955892e`. Internet and [shared Drive asset access](https://drive.google.com/drive/folders/1hLvzQw2h0uXg5mgshqAopj_o76ACAHY5?usp=drive_link) are required. The notebook checks configured checkpoint hashes.
4. Follow the [root run instructions](../README.md#setup--run) for the backup notebook and additional setup details. CPU inference is supported but slower. Training is recorded separately; running this notebook does not retrain models.

| Part | Behavior |
|---|---|
| 1 — Training curves | Displays saved B18 training and development logs with B11 references |
| 2 — Development evaluation | Runs the three B18 seeds if the development bundle is available; otherwise labels historical reference metrics. B11 and paper values are stored references |
| 3 — Pipeline demo | Runs segmentation, B18 food review or B11 fallback, confirmed intake tracking, and Gordon recommendations |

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

The formal split has 2,135 training, 538 development, and 506 held-out test dishes. This notebook's displayed batch results remain development results. The separate [experiment 027 final evaluation](../experiments/027-heldout-test/README.md), completed December 8 with fixed development-selected weights, reports test scores of 0.2799 for B11 and 0.2627 for B18 + simulated additions. Its paired interval includes zero, and downstream planning did not improve. Saved predictions support fast CPU metric verification; fresh image inference has separate GPU instructions. No model was retrained. Nutrition5k paper test values are external context, not a matched baseline.

Evidence and details:

- [Final architecture, training recipe, and component interfaces](../docs/architecture.md)
- [B18/B19 experiment overview](../experiments/024-tapped-foods-gpu/README.md)
- [B18 training and comparison record](../experiments/024-tapped-foods-gpu/results/RUN_NOTES_B18.md)
- [Split manifests and grouping](../data/splits/README.md)

## Saved run artifacts

Each Part 3 execution creates a unique directory under `ASSETS_DIR/runs/` containing `original.png`, `food_mask.png`, `crop.png`, `intake.sqlite3`, `pipeline_summary.json`, `menu.json`, and `recommendations.json`. Export those artifacts if they are needed after a Colab session ends.

The saved notebook demonstrates an executed handoff through the pipeline. It does not establish recommendation-quality improvements or clinical benefit. Keep raw datasets, private profiles/logs, and large external checkpoints outside the public repository.
