# Shared implementation

This directory contains shared data preparation (`build_splits.py`,
`download_photos.py`, `html_plate_review.py`), nutrition evaluation (`evaluate.py`),
while historical A/B integration checks now live in
[legacy-b](../experiments/legacy-b/README.md).

## Final integrated entry point

Use [Final_results_with_Pipeline_demo.ipynb](../final/Final_results_with_Pipeline_demo.ipynb)
for the final **A → B18 with food review → C → D** demonstration. It uses
B18 seed 0 and an explicit B11 fallback when review is skipped. The
[root setup guide](../README.md#setup--run) describes asset access and execution;
the [architecture](../docs/architecture.md) describes current interfaces.

## Implementation locations

| Location | Role |
|---|---|
| [A_food_segmentation](../A_food_segmentation/README.md) | SAM runtime, decoder adaptation, and standalone segmentation |
| [B_nutrition_estimation](../B_nutrition_estimation/README.md) | Current B18 inference and explicit B11 skip-review fallback |
| [experiments/024](../experiments/024-tapped-foods-gpu/README.md) | Archived B18/B19 training source, settings, and results |
| [C_daily_tracking](../C_daily_tracking/README.md) | Reference targets, SQLite intake tracking, and dated menu access |
| [D_meal_planning](../D_meal_planning/README.md) | Menu-combination ranking and the C→D adapter |
| [tests](../tests/) | Existing component and interface checks |

Current reusable B18 model/loading code is in
[B_nutrition_estimation/b18_runtime.py](../B_nutrition_estimation/b18_runtime.py).
The pinned final notebook retains its self-contained model definitions for report reproduction. Its recorded training
source uses the historical B11 workspace setup described in
[024's run notes](../experiments/024-tapped-foods-gpu/results/RUN_NOTES.md).
Archived experiment code can depend on its restored source environment; it is
not interchangeable with every script in the current root component packages.

Experiments should reuse the formal [split manifests](../data/splits/README.md)
and shared evaluation definitions. Preserve executed source snapshots and
historical records when updating the integrated implementation.
