# ECE539-Grp5-FoodNutritionEst

ECE 539 Fall 2026, Group 5: Photo-Based Daily Nutrition and Gordon Meal Planning.

## Setup & Run

Start with [Final results and pipeline demo](final/Final_results_with_Pipeline_demo.ipynb).

**[Open the notebook in Google Colab](https://colab.research.google.com/github/xychen5165/ECE539-Grp5-FoodNutritionEst/blob/main/final/Final_results_with_Pipeline_demo.ipynb)**

The Colab link opens the notebook directly from this GitHub repository. If the link does not load, [download the backup notebook from Google Drive](https://drive.google.com/file/d/1ivw8bR8PQGvEf3Otj5Og4Mhdnrrmkgte/view) and use **File > Upload notebook** in Colab.

1. Select a GPU runtime (T4 recommended) and choose **Run all**. Confirm **Run anyway** if Colab asks whether to execute the notebook. CPU inference is supported and takes longer.
2. **Setup & Auto-Fetch** downloads the model checkpoints and demo assets from the shared Drive folder, installs inference dependencies, and fetches the notebook's pinned source revision. Internet access and access to the shared folder are required.
3. The default demo uses the bundled photo and predefined food additions so it can run without input during execution. Alternatively, run the code cells in order, starting with **Setup & Auto-Fetch**. The notebook uses pretrained checkpoints for inference.

The notebook contains three parts:

| Part | What it does |
|---|---|
| 1 — Training curves | Displays saved training logs and development-error curves. |
| 2 — Development evaluation | Runs three B18 checkpoints when the development evaluation bundle is available; otherwise explicitly displays historical reference metrics. |
| 3 — Pipeline demo | Runs SAM segmentation, B18 food proposals and additions (or explicit B11 fallback), daily intake tracking, and Gordon menu recommendations. |

**Current evaluation status.** The shared Drive folder includes `dev_eval_bundle.zip`, which contains the development manifest and its original and cropped images. A fresh Colab T4 run evaluated 538 development images across three B18 checkpoints and produced a normalized nutrient MAE of 0.2556 with simulated additions. Part 2 displays labeled historical reference metrics if the bundle is unavailable.

To test your own photo, upload it to Colab, set `CUSTOM_IMAGE_PATH` in Setup, and rerun Setup and Part 3. This enables interactive review and clears the bundled demo additions. Enter missing food names or IDs, press Enter to confirm the list, or enter `/skip` to use B11. Check the demo daily targets, breakfast, and consumed fraction before interpreting the logged totals.

Part 3 uses a saved menu snapshot when available; otherwise it requests the Gordon menu for the configured `DEMO_DATE` and `MENU_MEAL`. The default date is December 6, 2026. Change these settings to request a different menu. Results are saved under `ASSETS_DIR/runs/`, including the mask, crop, intake database, menu, recommendations, and pipeline summary.

## Goal and current status

Based on our November 1, 2026 proposal, we plan to build a system that estimates meal nutrients from photos, tracks user-confirmed intake against editable daily targets, and recommends Gordon meals based on remaining needs and dietary preferences. Nutrition5k supplies photo-regression data; Gordon's published menu supplies serving and nutrition data for recommendations.

The planned pipeline connects four components:

1. **A - Food segmentation:** frozen SAM ViT-B generates food-region masks and passes a masked RGB image to B.
2. **B - Nutrition estimation:** frozen CLIP ViT-B/32 produces 512-dimensional features. A team-trained MLP predicts mass, energy, protein, carbohydrate, and fat.
3. **C - Daily tracking:** calculates daily targets, records confirmed consumption and corrections, and supplies remaining needs and dated Gordon menu data.
4. **D - Meal planning:** ranks food and serving combinations against daily goals and dietary constraints. Users confirm consumption before a recommendation enters their intake log.

The training plan uses a 512 → 128 (ReLU) → 5 (Softplus) MLP with frozen SAM and CLIP. Evaluation includes a training-set median baseline, original-versus-masked image comparison, and joint meal ranking versus protein-only ranking. See the [architecture and evaluation plan](docs/architecture.md) for interfaces, settings, rationale, and remaining uncertainties.

We have tested Gordon menu retrieval and a basic recommendation prototype independently. Photo inference, target calculation, joint planning, and end-to-end integration are planned. Data access, image-label matching, plate grouping, and compute availability still require verification.

Repository: https://github.com/xychen5165/ECE539-Grp5-FoodNutritionEst

## Start here

- [Contribution guide](CONTRIBUTING.md): branches, reviews, experiments, and public-repository rules.
- [Architecture](docs/architecture.md): component and interface planning.
- [Work plan](docs/work-plan.md): responsibilities, milestones, and open decisions.
- [Development log](docs/development-log.md): attempts, outcomes, and lessons.
- [Data guide](data/README.md): access and split requirements.
- [Experiments](experiments/README.md): run records and evidence.
- [References](docs/references.md): sources supporting the design.

## Layout

```text
A_food_segmentation/       Component A: food segmentation and data preparation
B_nutrition_estimation/    Component B: nutrition estimation
C_daily_tracking/         Component C: daily nutrition tracking
D_meal_planning/           Component D: meal planning
final/                    Integrated team deliverable
.github/                  Task, experiment, and pull request templates
src/                      Shared implementation
data/                     Data access documentation and split manifests
experiments/              Experiment settings, notebooks, and small results
docs/                     Architecture, work plan, development log, and references
```

Add `app/` when product development starts and `tests/` alongside implementation checks.

## Earlier training and data preparation scripts

Python 3.13. Data stays outside the repository, in `data/` next to the repository folder (`c:\Projects\data\nutrition5k`); scripts look there by default or take `--data-root`.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Pipeline, in order (run from the repository folder with `.venv/Scripts/python`):

| Step | Command | Output |
|---|---|---|
| Split files | `src/build_splits.py` | `data/splits/` ([README](data/splits/README.md)) |
| Photos | `src/download_photos.py` | 3,262 overhead photos, 1.3 GB, outside Git |
| Median baseline | `B_nutrition_estimation/baseline_median.py` | [experiments/001-median-baseline](experiments/001-median-baseline/README.md) |
| CLIP features | `B_nutrition_estimation/extract_clip_features.py` | 512 numbers per photo, outside Git ([details](B_nutrition_estimation/README.md#clip-features)) |
| Regression head | `B_nutrition_estimation/train_head.py --model mlp --loss l1` | [experiments/002-clip-head-original](experiments/002-clip-head-original/README.md) |
| Ingredient-composition head | `B_nutrition_estimation/train_ingredient_head.py --mode composition --ingredient-weight 0.1` | [experiments/016-ingredient-composition](experiments/016-ingredient-composition/README.md) |

## Reproducibility and delivery

Use common physical-plate-group splits and shared evaluation code across comparable experiments. Keep configurations, small metrics, and run records in Git; document external access for datasets and model weights. See the [run template](experiments/run-template.md).

For final submission, record the repository commit or release used to produce the reported results. Keep Canvas-name-to-GitHub identity mappings and private submission files outside this public repository.
