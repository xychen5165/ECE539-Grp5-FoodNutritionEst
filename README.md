# ECE539-Grp5-FoodNutritionEst

ECE 539 Fall 2026, Group 5: Photo-Based Daily Nutrition and Gordon Meal Planning.

## Setup & Run

Start with [Final results and pipeline demo](final/Final_results_with_Pipeline_demo.ipynb).

**[Open the notebook in Google Colab](https://colab.research.google.com/github/xychen5165/ECE539-Grp5-FoodNutritionEst/blob/main/final/Final_results_with_Pipeline_demo.ipynb)**

**Photo distance and viewpoint experiment:** See [Experiment 028](experiments/028-photo-distance-angle/) for a four-photo comparison of the same unchanged Gordon meal.
The folder contains the photos, SAM masks/crops, comparison plots, saved predictions, and reproduction instructions.

The Colab link opens the notebook directly from this GitHub repository. If the link does not load, [download the backup notebook from Google Drive](https://drive.google.com/file/d/1ivw8bR8PQGvEf3Otj5Og4Mhdnrrmkgte/view) and use **File > Upload notebook** in Colab.

1. To view the saved charts and demo outputs, open the notebook without running it. To reproduce them, save a copy to your Drive, connect to a GPU runtime (T4 recommended), and choose **Run all**. Confirm **Run anyway** if prompted. If Colab disables automatic execution of multiple cells, run each code cell in order with its play button or **Shift+Enter**. Parts 1–3 can run on CPU more slowly; Part 4 requires a CUDA GPU.
2. **Setup & Auto-Fetch** downloads the model checkpoints and demo assets from the shared Drive folder, installs inference dependencies, and fetches the notebook's pinned source revision. Internet access and access to the shared folder are required.
3. The default demo uses the bundled photo and predefined food additions so it can run without input during execution. Alternatively, run the code cells in order, starting with **Setup & Auto-Fetch**. The notebook uses pretrained checkpoints for inference.

The notebook contains four parts:

| Part | What it does |
|---|---|
| 1 — Training curves | Displays saved training logs and development-error curves. |
| 2 — Development evaluation | Runs three B18 checkpoints on 538 development dishes when the development bundle is available; otherwise displays labeled historical references. B11 and paper values are stored references. |
| 3 — Pipeline demo | Runs SAM segmentation, B18 food proposals and additions (or explicit B11 fallback), daily intake tracking, and Gordon menu recommendations. |
| 4 — Independent-test evaluation | Computes fresh B11/B18 predictions on 506 test dishes from prepared RGB images and fixed SAM crops, then replays C/D with the frozen menu and targets. Reports the mean of three separate seed metrics, paired intervals, tables, and a comparison chart. |

**Current evaluation status.** The shared Drive folder includes `dev_eval_bundle.zip`, which contains the development manifest and its original and cropped images. A fresh Colab T4 run evaluated 538 development images across three B18 checkpoints and produced a normalized nutrient MAE of 0.2556 with simulated additions. Part 2 displays labeled historical reference metrics if the bundle is unavailable.

**Independent-test reproduction (Part 4).** Run Setup, then Part 4 on a CUDA GPU. The [test_eval_bundle.zip](https://drive.google.com/file/d/1xiXUv--9zMdyo1dDm45v-yPfjJhVO0uK/view) is kept with `dev_eval_bundle.zip` and the weights in the [shared asset folder](https://drive.google.com/drive/folders/1hLvzQw2h0uXg5mgshqAopj_o76ACAHY5). It contains the 506 test RGBs, precomputed fixed-SAM crops, labels, and simulated food-list inputs, with no saved predictions or report metrics. Part 4 checks inputs and fixed checkpoints, recomputes predictions for B11 and B18 seeds 0, 1, and 2, and runs the frozen C/D replay. It does not retrain models or rerun SAM. The first run downloads/extracts the ZIP if needed; later runs reuse `ASSETS_DIR/heldout_test/test_inputs/`. If runtime access to Drive is restricted, upload the ZIP to `/content/test_eval_bundle.zip`. Progress bars lead to this run's result tables, paired intervals, and chart. Logs and results are saved under `ASSETS_DIR/heldout_test/cached_input_runs/`. The notebook also includes completed test tables and a chart, visible without execution; rerunning Part 4 replaces that saved display.

To test your own photo, upload it to Colab, set `CUSTOM_IMAGE_PATH` in Setup, and rerun Setup and Part 3. This enables interactive review and clears the bundled demo additions. Enter missing food names or IDs, press Enter to confirm the list, or enter `/skip` to use B11. Check the demo daily targets, breakfast, and consumed fraction before interpreting the logged totals.

Part 3 uses a saved menu snapshot when available; otherwise it requests the Gordon menu for the configured `DEMO_DATE` and `MENU_MEAL`. The default date is December 6, 2026. Change these settings to request a different menu. Results are saved under `ASSETS_DIR/runs/`, including the mask, crop, intake database, menu, recommendations, and pipeline summary.

## Final system: B18 with food review

The implemented pipeline estimates meal nutrients from a photo, records confirmed intake, and recommends Gordon menu combinations against remaining daily targets. **B18 is the final nutrition model.** B11 is the matched experimental baseline and the explicit fallback when food review is skipped. The notebook runs inference with team-trained checkpoints; it does not retrain the models.

| Stage | Implemented behavior and handoff |
|---|---|
| A — Food segmentation | SAM ViT-B with a team-fine-tuned mask decoder; image and prompt encoders remain frozen. The mask defines a natural RGB crop with a 10% margin. Both the original photo and crop go to B18. |
| B18 — Nutrition estimation | CLIP ViT-B/16 encodes both views. Two 512→64 branches form a 128-dimensional representation. B18 predicts total mass and ingredient shares, then computes nutrients from ingredient grams and a training-derived per-gram table. Food suggestions can be supplemented by the user before the prediction goes to C. |
| C — Daily tracking | Applies the consumed fraction once, stores confirmed intake in SQLite, and computes daily totals and remaining targets. It also provides dated Gordon menu data to D. |
| D — Meal planning | Ranks combinations of menu items and serving amounts against energy, protein, carbohydrate, and fat targets, subject to exclusions and an optional energy ceiling. Recommendations require confirmation before being logged as consumed. |

Part 3 uses **B18 seed 0**, with predefined additions for the bundled photo or interactive additions for a custom photo. It is not a three-model ensemble. The demo uses configured daily targets and an optional example breakfast; the C package separately supports profile-based target calculation.

## Evaluation and evidence

- [Experiment 028 — Same-meal capture sensitivity](experiments/028-photo-distance-angle/README.md) records four-photo distance/viewpoint results, masks, figures, and reproduction instructions.

Nutrition5k is split by inferred physical plate group into **2,135 training, 538 development, and 506 held-out test dishes**. The table below retains historical development results, with checkpoints selected on development data. The separate fixed-model final test evaluation, completed December 8, reports B11 0.2799 and B18 + simulated additions 0.2627 normalized nutrient MAE. The paired interval includes zero, and improved downstream recommendations were not established. Part 2 covers development evaluation; Part 4 now reproduces the independent-test inference and downstream replay using prepared RGB images and fixed SAM crops. Its saved December 9 run reports the same headline test values.

- [Experiment 026 — Downstream development evaluation](experiments/026-b18-system-evaluation/README.md) replays 538 development dishes through intake tracking and Gordon meal planning. It includes planning metrics, diagnostic cases, and reproduction commands.
- [Experiment 027 — Held-out final evaluation](experiments/027-heldout-test/README.md) evaluates the fixed models on 506 test dishes and replays their downstream planning outcomes. It includes the protocol, saved predictions, access caveats, GPU reproduction commands, and CPU-only verification of stored results.

| Model / food-list condition | Historical normalized nutrient MAE, mean ± SD over 3 seeds |
|---|---|
| B11 — no food-list input | 0.2778 ± 0.0002 |
| B18 auto — model proposals within a simulated menu | 0.5153 ± 0.0138 |
| B18 auto-adds — proposals plus simulated user additions | 0.2555 ± 0.0013 |
| B18 tapped — correct visible-food list | 0.2365 ± 0.0043 |

The score is the mean of energy, protein, carbohydrate, and fat MAEs divided by their respective training means; mass MAE is separate. These are averages of individual-seed scores, not scores of averaged predictions or per-dish percentage errors. See the [B18 training and comparison record](experiments/024-tapped-foods-gpu/results/RUN_NOTES_B18.md) for losses, updated/frozen parameters, matched settings, per-target errors, and paired confidence intervals.

The batch evaluation's 65-item menus are simulated and contain the true ingredients. Additions and tapped lists are derived from annotations to simulate user input. The single-photo demo proposes foods from the vocabulary without that simulated-menu restriction, so the batch scores do not directly measure its unrestricted performance. Auto-adds has a lower point estimate than B11, but all three paired 95% intervals include zero. The tapped improvement is conditional on a correct food list. Neither result establishes fully automatic or Gordon-photo accuracy. The saved Colab rerun's auto-adds score is 0.2556; the table above preserves the historical experimental values.

See the [final architecture](docs/architecture.md) for training settings, interfaces, the demonstrated example, and remaining evaluation limits. Nutrition5k paper test values shown in the notebook are external context, not a matched baseline proving an improvement over the paper.

## Start here

- [Contribution guide](CONTRIBUTING.md): branches, reviews, experiments, and public-repository rules.
- [Architecture](docs/architecture.md): final B18 design, training, interfaces, evidence, and limitations.
- [Work plan](docs/work-plan.md): responsibilities, milestones, and open decisions.
- [Development log](docs/development-log.md): attempts, outcomes, and lessons.
- [Data splits](data/splits/README.md): current counts, plate grouping, manifests, and data preparation.
- [Experiments](experiments/README.md): run records and evidence.
- [References](docs/references.md): sources supporting the design.

## Layout

```text
A_food_segmentation/       Component A: food segmentation and data preparation
B_nutrition_estimation/    Current B18 inference and B11 skip-review fallback
C_daily_tracking/         Component C: daily nutrition tracking
D_meal_planning/           Component D: meal planning
final/                    Integrated team deliverable
.github/                  Task, experiment, and pull request templates
src/                      Shared implementation
data/                     Data access documentation and split manifests
experiments/              Experiment settings, notebooks, and small results
docs/                     Architecture, work plan, development log, and references
tests/                    Component and interface checks
```

The notebook is the integrated demonstration entry point. Historical proposal plans and individual experiment records describe earlier stages of development.

## Current inference environment

The root `requirements.txt` now targets B18 inference and evaluation, not the early
frozen-feature training environment. Use a separate Python 3.11 environment.
Install a matching PyTorch/torchvision pair for your machine first (the recorded
GPU evaluation used PyTorch 2.8.0 with CUDA 12.8), then run
`python -m pip install -r requirements.txt`. In Colab, the final notebook Setup
retains the runtime's PyTorch/torchvision pair and installs its own dependencies.
These are direct requirements, not a fully locked reproduction environment;
each historical experiment retains its executed environment record.

Current B18 inference is also available through
[B_nutrition_estimation/b18_runtime.py](B_nutrition_estimation/b18_runtime.py).
See [component B](B_nutrition_estimation/README.md) for the API and
[tests/README.md](tests/README.md) for component versus experiment checks.

## Earlier training and data preparation scripts

Run the following historical commands only inside the
[restored pre-cleanup workspace](experiments/legacy-b/README.md). The old scripts
have moved out of the current B package.

These commands document the initial frozen-feature experiments. For the final B18 recipe, use the [recorded training commands and environment](experiments/024-tapped-foods-gpu/results/RUN_NOTES_B18.md); for inference, use the notebook setup above.

The following is historical setup documentation, not the current B18 install path.
Use the dependency versions captured in the relevant experiment rather than the
current root requirements when reproducing these early runs. Data stays outside the repository, in `data/` next to the repository folder (`c:\Projects\data\nutrition5k`); scripts look there by default or take `--data-root`.

```
python -m venv .venv
# Install the recorded dependencies for the selected historical experiment.
```

Pipeline, in order (run from the repository folder with `.venv/Scripts/python`):

| Step | Command | Output |
|---|---|---|
| Split files | `src/build_splits.py` | `data/splits/` ([README](data/splits/README.md)) |
| Photos | `src/download_photos.py` | 3,262 overhead photos, 1.3 GB, outside Git |
| Median baseline | `B_nutrition_estimation/baseline_median.py` | [experiments/001-median-baseline](experiments/001-median-baseline/README.md) |
| CLIP features | `B_nutrition_estimation/extract_clip_features.py` | 512 numbers per photo, outside Git ([historical source and restoration](experiments/legacy-b/README.md)) |
| Regression head | `B_nutrition_estimation/train_head.py --model mlp --loss l1` | [experiments/002-clip-head-original](experiments/002-clip-head-original/README.md) |
| Ingredient-composition head | `B_nutrition_estimation/train_ingredient_head.py --mode composition --ingredient-weight 0.1` | [experiments/016-ingredient-composition](experiments/016-ingredient-composition/README.md) |

## Reproducibility and delivery

Use common physical-plate-group splits and shared evaluation code across comparable experiments. Keep configurations, small metrics, and run records in Git; document external access for datasets and model weights. See the [run template](experiments/run-template.md).

For final submission, record the repository commit or release used to produce the reported results. Keep Canvas-name-to-GitHub identity mappings and private submission files outside this public repository.
