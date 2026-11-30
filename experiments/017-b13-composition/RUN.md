# B13 - ingredient-composition run and main integration

Status: **Completed on development**, three seeds; subsequently integrated into main at the owner's request on November 30, 2026. Independent teammate review has not been recorded.

## Question and setup

- Design/script contributor: xychen5165; execution: YifeiDorthy.
- Execution: November 30, 2026, 20:39:05–21:07:18 UTC including checks and smoke; 1,693 seconds. Full training loop: 1,636.937 seconds.
- Question: does replacing B11's final output layer with predicted mass and 191 ingredient shares, plus ingredient-share supervision, improve total-nutrient prediction?
- Matched baseline: [B11](../013-b-clip-vitb16/README.md), original RGB plus existing natural SAM crop, shared official CLIP ViT-B/16, blocks 10–11/post-LN/projection adapted after three head-only epochs; all other visual/text parameters frozen.
- B13 final layer: positive mass and softmax ingredient shares; grams = mass × share; nutrients = grams × the fixed training-only per-gram nutrient table. The model does not receive true mass or ingredients at inference.
- Loss: equally weighted L1 over the five normalized totals, plus 0.1 × ingredient-share cross-entropy. Head parameters: 90,432; selected visual parameters: 14,570,496.
- Training: seeds 0/1/2, 30 epochs each, best dev epoch per seed, AdamW head LR 0.001 / CLIP LR 0.00001, weight decay 0.001, batch size 8 with four accumulation steps, workers 2, dropout 0.5, mixed precision. [Retained protocol](protocol.json).
- Data: canonical 2,135 train / 538 dev dishes, 182 dev plate groups; train-only feature statistics, target means, ingredient vocabulary and per-gram table. Train SHA-256 `0fe38b0f6ff50e7031dea091da19675a76adfba533e44e2bff3276cd9e5b9fbd`; dev `c6462b3444676502915de5606891b4fbe162e248e186c3df7d7bd4d7ee179a31`. No test split evaluated.
- Metric: average absolute error for energy, protein, carbohydrate and fat, each normalized by its training mean. Lower is better; mass is excluded from this headline score. This is not average per-dish percentage error.
- Environment: Python 3.9.25, torch 2.8.0+cu128, OpenCLIP 2.24.0, NumPy 2.0.2; GPU 0, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition. [Environment](results/environment.json), [GPU/driver](results/gpu.txt).
- Execution workspace commit: `94249505a0853cef0494b183ef976c11ec246384`, with the unchanged B13 file added. Source branch commit: `b3560c3017e77f9a5b8f0650b13aefd014265ce3`. Source bytes, added-file provenance and exact historical commands are in [RUN_NOTES.md](results/RUN_NOTES.md).

## Evidence and outcome

| Seed | Best epoch | B13 error | B13 − B11 | Paired 95% interval |
|---|---:|---:|---:|---|
| 0 | 26 | 0.2803 | +0.0026 | [-0.0122, +0.0186] |
| 1 | 28 | 0.2809 | +0.0030 | [-0.0097, +0.0164] |
| 2 | 29 | 0.2845 | +0.0065 | [-0.0077, +0.0216] |

B13 mean ± sample SD: **0.2819 ± 0.002272**, versus B11 **0.277833 ± 0.000208**. All intervals include zero; B13 does not establish improvement. B11 remains the lower-error method by the three-run mean. Paired differences use saved prediction precision and need not equal subtraction of the rounded table scores.

[Metrics](results/B13/metrics.json), [90-epoch training log](results/B13/training_log.csv), [paired comparison](results/paired_vs_B11.json), per-seed `dev_predictions_seed*.csv` and `dev_ingredients_seed*.csv` under [results/B13](results/B13/), and [full console log](results/train.log) retain the evidence. Self-test and one-epoch smoke passed. All three best checkpoints reloaded, all warmup/frozen/update checks passed, and 532 protected earlier files retained their hashes. [Server checks](results/server_validation.json), [record checks](results/record_validation.json).

Ingredient diagnostics summarize the training vocabulary; truncated top-five ingredient CSVs cannot reconstruct all 191 predicted ingredient weights. Development checkpoint selection and repeated dev use limit generalization claims. No independent final-test result is claimed.

## Review the retained records without training

From the main repository root, use Python with NumPy:

```bash
python experiments/017-b13-composition/results/verify_records.py "$PWD"
```

The verifier checks the retained settings, 90 epoch rows, all three seeds, source fingerprint, identical B11 dev IDs/groups/labels and feature hashes, and independently recomputes headline scores from CSVs. It updates only the small `results/record_validation.json` report. It does not load images, checkpoints or test data.

To rerun the supplied paired comparison, prepare a fresh external B11 workspace and restore the unchanged scripts to their expected import paths:

```bash
REPO="$PWD"
WS=/tmp/food-nutrition-b13-new-review
python experiments/013-b-clip-vitb16/code/prepare_workspace.py --destination "$WS"
cp experiments/017-b13-composition/code/train_b13_composition.py "$WS/B_nutrition_estimation/"
cp experiments/017-b13-composition/code/train_ingredient_head.py "$WS/B_nutrition_estimation/"
python "$WS/B_nutrition_estimation/train_ingredient_head.py" \
  --compare "$REPO/experiments/017-b13-composition/results/B13" \
  "$REPO/experiments/013-b-clip-vitb16/results/B11" \
  > /tmp/food-nutrition-b13-paired-review.json
```

The comparison imports torch and NumPy, but performs CPU-only computation over saved dev predictions. No training or network operation is part of these review commands. The source files under `code/` are archival snapshots: they must be copied into `B_nutrition_estimation/` as above, rather than executed in their archive directory.

For a separately authorized new training run, use a fresh external workspace with a recorded Git snapshot, the original environment/inputs/caches, and fresh output paths. Do not rerun historical commands into the completed smoke or full output folders. Exact original commands, source hashes, warnings and the read-only inspection error are retained in [original run notes](results/RUN_NOTES.md). No further training was performed during this integration.

## Storage and integration scope

Large artifacts stay at `yuyf@117.74.66.56:/home/yuyf/cs539/b13-composition-20261130/run/results/B13/checkpoints/seed0.pt`, `seed1.pt`, `seed2.pt`. Existing inputs remain `/home/yuyf/cs539/b6-inputs`; ViT-B/16 weights and feature arrays remain in `/home/yuyf/cs539/b11-clip-vitb16-20261129/`. Access requires the server account. No raw imagery, crops, feature arrays, checkpoints or credentials are committed.

Original B13 result files are retained byte-for-byte from `b13-results` commit `5a9c9743edb3694879455c1f7478bafaacaed3a6`; the original run notes describe their pre-main status. This integration adds only 017 and updates the experiment index, results summary and experiment-local development log. The unchanged comparison dependency is archived in 017/code so product code and older experiments stay unchanged. Other changes inherited by the source branch, including 016, are not imported. The 016 contextual reference in README links to the original source commit.
