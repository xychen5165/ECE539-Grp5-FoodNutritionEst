# Experiment 024: B18 food-list run

B18 completed for seeds 0, 1 and 2, 30 epochs each. The script and requested settings were unchanged. Only B18 was requested in the latest instruction. B19 smoke/full training and B19 comparisons were not run. The fixed self-test includes small stand-ins for both architectures; that is not a B19 dataset training run.

These are development results (538 dishes, 182 inferred plate groups), selected using development error. The held-out test split was not read. No ensemble or additional variants were trained. No commit, push, pull request or merge was performed.

## Outcome

| Run / list | 3-seed mean ± sample SD |
| --- | --- |
| B11 | 0.2778 ± 0.0002 |
| B15 | 0.2705 ± 0.0008 |
| B16 | 0.2685 ± 0.0006 |
| B18 | 0.2365 ± 0.0043 |
| B18-auto | 0.5153 ± 0.0138 |
| B18-auto-adds | 0.2555 ± 0.0013 |
| B18-menu65 | 0.5049 ± 0.0112 |
| B18-all | 0.5447 ± 0.0191 |

The score averages energy, protein, carbohydrate and fat MAEs divided by their respective training means. Mass is reported separately. This is not per-dish percentage error or accuracy. All table entries are means of individual seed scores, not scores of averaged predictions.

The tapped list is simulated from the annotated visible ingredients; all 14 hidden-type ingredients are offered for every plate. Auto-adds simulates a user adding missed true visible ingredients. Both use user-information assumptions and must not be presented as fully automatic photo-only performance. The 65-item menu is simulated from Nutrition5k ingredients and includes the dish ingredients; it is not an actual Gordon menu. Auto uses that candidate menu. The all condition offers all 191 training ingredients.

## Interpretation

The tapped-list mean is 0.2365 versus 0.2778 for B11, a relative reduction of approximately 14.9%. Each seed-matched paired 95% interval is below zero. This supports an improvement under the simulated correct-user-list condition on development data, not a claim of improved fully automatic or Gordon-photo accuracy.

Automatic lists score 0.5153 and are worse than B11 in all three paired intervals. They retain a median of one visible item per plate and find only 24.1–25.5% of true visible foods. The list-constrained output cannot allocate mass to excluded foods, which is consistent with the large nutrient errors. The same checkpoints produce the same total mass across all five lists: the mass prediction does not depend on list membership. Mean mass MAE is 37.101 g versus 37.011 g for B11, so the tapped improvement is in nutrient composition rather than an improvement in mass accuracy.

User-adds has a lower point estimate (0.2555), but all three paired 95% intervals include zero; evidence of improvement over B11 is not conclusive for that setting. Menu-only and all-ingredient inference are also worse than B11. These are different inference lists on the selected tapped-trained model, not separately trained models for each list.

## Per-seed checkpoints and paired comparisons

| Seed | Best epoch | Tapped score | Reported seed duration (s) |
| --- | --- | --- | --- |
| 0 | 19 | 0.2359 | 570.203 |
| 1 | 23 | 0.2411 | 574.700 |
| 2 | 23 | 0.2325 | 574.002 |

Paired plate-group bootstrap uses 1,000 resamples with seed 0, matched dish IDs and seed-matched B11 predictions. Differences are B18 condition minus B11; negative values favor the new condition.

| Comparison | Seed | Difference | 95% interval | Interval below zero |
| --- | --- | --- | --- | --- |
| B18 vs B11 | 0 | -0.0417 | [-0.0709, -0.015] | True |
| B18 vs B11 | 1 | -0.0367 | [-0.0613, -0.0145] | True |
| B18 vs B11 | 2 | -0.0455 | [-0.0702, -0.0227] | True |
| B18-auto vs B11 | 0 | 0.2269 | [0.1798, 0.2822] | False |
| B18-auto vs B11 | 1 | 0.2531 | [0.205, 0.3026] | False |
| B18-auto vs B11 | 2 | 0.2324 | [0.1936, 0.2729] | False |
| B18-auto-adds vs B11 | 0 | -0.0235 | [-0.0512, 0.0033] | False |
| B18-auto-adds vs B11 | 1 | -0.0212 | [-0.0424, 0.0006] | False |
| B18-auto-adds vs B11 | 2 | -0.0222 | [-0.0465, 0.0001] | False |

## Per-target absolute errors

Mean of the three seed MAEs. Values retain the precision of the stored evaluation metrics.

| Run / list | Mass (g) | Energy (kcal) | Protein (g) | Carbohydrate (g) | Fat (g) |
| --- | --- | --- | --- | --- | --- |
| B11 | 37.011 | 57.330 | 5.214 | 4.903 | 4.436 |
| B15 | 34.048 | 53.964 | 5.035 | 4.908 | 4.350 |
| B16 | 36.513 | 54.658 | 4.824 | 4.854 | 4.401 |
| B18 | 37.101 | 53.163 | 4.182 | 4.215 | 3.712 |
| B18-auto | 37.101 | 103.360 | 9.888 | 8.676 | 8.503 |
| B18-auto-adds | 37.101 | 57.138 | 4.590 | 4.409 | 4.070 |
| B18-menu65 | 37.101 | 101.094 | 10.373 | 8.543 | 7.840 |
| B18-all | 37.101 | 107.466 | 10.665 | 10.063 | 8.339 |

## Automatic food-list statistics

| Seed | Median visible items kept | Fraction true visible foods found | Fraction kept foods that are true |
| --- | --- | --- | --- |
| 0 | 1.0 | 0.2547 | 0.5508 |
| 1 | 1.0 | 0.2407 | 0.5025 |
| 2 | 1.0 | 0.2413 | 0.5084 |

## Matched conditions and integrity

Result-branch base: `4cabd8f4e0859da4868381bb0cebaccdbc14659f`. Restored B11 workspace base: `94249505a0853cef0494b183ef976c11ec246384`. Branch: `024-tapped-foods-results`.

Inputs are the same original RGBs and fixed natural predicted-mask crops used by B11. Both cached ViT-B/16 input feature files match the formal B11 feature manifest. Train/dev manifests match between the restored source and the result checkout. There are 2,135 training dishes and 538 development dishes. Vocabulary, per-gram table, target scales and depth normalization are fitted on training dishes only. B18 has no depth input to its neural model; the unchanged script still reads and verifies the shared depth file.

B11 architecture/recipe: ViT-B/16 with two 512→64 branches, fused size 128, dropout 0.5, batch 8 with four accumulation steps, AdamW, head learning rate 0.001, selected-CLIP learning rate 0.00001, weight decay 0.001, 30 epochs, three head-only warmup epochs. Blocks 10/11, post-LN and projection are trainable after warmup. The new output predicts mass and ingredient shares; the original B11 final layer is unused. The loss is normalized total-target L1 + 0.1 × share cross-entropy + presence BCE. The presence classifier receives detached fused features. All recorded frozen/updated parameter and checkpoint reload checks passed.

| Input | SHA-256 |
| --- | --- |
| script | `86e99ec4783a78a84f6a0faf8d2fa37e24454d6e8618c29781da36ce64067956` |
| depth | `5cfce1a9d156e9211701536e7e266a0c48adc76c5da55f0ce90c0c299762fa05` |
| metadata | `881df31f27c2343d0ce219964527e0796f6ddadd60701ce6840fa801e8c2a960` |
| clip_original.npz | `e1e4b05826056fca4751779bfc3f7c843090a1ad1f3a790c789dc4aec78af774` |
| clip_crop.npz | `881f933eff7b9e1af4dc98e5b2588293f874fd132d6aaa0d6e67d3ab4490bafd` |
| train | `0fe38b0f6ff50e7031dea091da19675a76adfba533e44e2bff3276cd9e5b9fbd` |
| dev | `c6462b3444676502915de5606891b4fbe162e248e186c3df7d7bd4d7ee179a31` |
| clip_b16 | `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f` |
| clip_b32 | `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` |

Protected B11, B13 and 021 run folders: **113 files before / 113 after; unchanged = True**. Input files and cached CLIP weights also remain unchanged. See `protected_files_check.json`; detailed before/after snapshots remain in `/home/yuyf/cs539/b18-tapped-20261205/audit`.

## Environment and exact commands

```json
{
  "python": "3.9.25",
  "python_executable": "/home/yuyf/cs539/b6-env/bin/python",
  "torch": "2.8.0+cu128",
  "open_clip": "2.24.0",
  "numpy": "2.0.2",
  "gpu": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
  "cuda": "12.8",
  "platform": "Linux-5.14.0-687.15.1.el9_8.x86_64-x86_64-with-glibc2.34"
}
```

GPU visibility was restricted to device 0. `PYTHONDONTWRITEBYTECODE=1`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` were set to avoid bytecode changes and unexpected model downloads. No packages were installed, upgraded or removed. Paired comparisons used the same Python shown above.

### self-test

Working directory: `/home/yuyf/cs539/b18-tapped-20261205/source`. Start: `2026-12-05T18:56:44.899084+00:00`. Finish: `2026-12-05T18:56:53.749848+00:00`. Exit code: 0.

```bash
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b18_tapped.py --self-test --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b18-tapped-20261205/checkout/data/splits/train_dev_depth_features.csv
```

### smoke-B18

Working directory: `/home/yuyf/cs539/b18-tapped-20261205/source`. Start: `2026-12-05T18:56:53.750538+00:00`. Finish: `2026-12-05T18:57:57.426770+00:00`. Exit code: 0.

```bash
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b18_tapped.py --variant B18 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b18-tapped-20261205/checkout/data/splits/train_dev_depth_features.csv --output-root /home/yuyf/cs539/b18-tapped-20261205/run/smoke-B18 --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --epochs 1 --warmup-epochs 0 --seeds 0
```

### full-B18

Working directory: `/home/yuyf/cs539/b18-tapped-20261205/source`. Start: `2026-12-05T18:57:57.427602+00:00`. Finish: `2026-12-05T19:26:55.289818+00:00`. Exit code: 0.

```bash
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b18_tapped.py --variant B18 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b18-tapped-20261205/checkout/data/splits/train_dev_depth_features.csv --output-root /home/yuyf/cs539/b18-tapped-20261205/run/results --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --epochs 30 --warmup-epochs 3 --seeds 0 1 2
```

### paired_B18_vs_B11

Working directory: `/home/yuyf/cs539/b18-tapped-20261205/checkout`. Start: `2026-12-05T19:26:55.293919+00:00`. Finish: `2026-12-05T19:26:56.474374+00:00`. Exit code: 0.

```bash
/home/yuyf/cs539/b6-env/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/024-tapped-foods-gpu/results/B18 experiments/013-b-clip-vitb16/results/B11
```

### paired_B18-auto_vs_B11

Working directory: `/home/yuyf/cs539/b18-tapped-20261205/checkout`. Start: `2026-12-05T19:26:56.474717+00:00`. Finish: `2026-12-05T19:26:57.646146+00:00`. Exit code: 0.

```bash
/home/yuyf/cs539/b6-env/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/024-tapped-foods-gpu/results/B18-auto experiments/013-b-clip-vitb16/results/B11
```

### paired_B18-auto-adds_vs_B11

Working directory: `/home/yuyf/cs539/b18-tapped-20261205/checkout`. Start: `2026-12-05T19:26:57.646487+00:00`. Finish: `2026-12-05T19:26:58.822553+00:00`. Exit code: 0.

```bash
/home/yuyf/cs539/b6-env/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/024-tapped-foods-gpu/results/B18-auto-adds experiments/013-b-clip-vitb16/results/B11
```

## Per-seed timing evidence (UTC)

| Seed | First epoch start estimate | Last epoch completion observed | Features written |
| --- | --- | --- | --- |
| 0 | 2026-12-05T18:58:07.233584+00:00 | 2026-12-05T19:07:04.352354+00:00 | 2026-12-05T19:07:37.434276+00:00 |
| 1 | 2026-12-05T19:07:40.026984+00:00 | 2026-12-05T19:16:41.405915+00:00 | 2026-12-05T19:17:14.725415+00:00 |
| 2 | 2026-12-05T19:17:17.458929+00:00 | 2026-12-05T19:26:18.087056+00:00 | 2026-12-05T19:26:51.458546+00:00 |

The original training script does not print seed initialization start/end timestamps. First-epoch start is reconstructed from the observed epoch-completion timestamp minus its recorded duration; it excludes model initialization. The completion timestamps are observed console times, and feature timestamps are filesystem modification times. They are not asserted to be exact seed-process boundaries. Exact step boundaries and all console observations are recorded separately.

## Warnings, errors, retries and deviations

- The first extra audit used the old B/32 input preflight hashes instead of the formal B11 ViT-B/16 feature manifest and stopped before training. This audit reference was corrected; both actual input files match the formal B11 hashes. No input or training code was changed.
- SSH connections occasionally closed before commands started. Read/setup connections were retried, with tmux-session existence checked before launch. The B18 self-test, smoke run and full run each ran once; there was no training retry.
- The self-test emitted a PyTorch warning about converting a tensor requiring gradients to a scalar in an assertion. The assertion passed; code was left unchanged.
- Importing `timm.models.layers` emitted a deprecation FutureWarning from the installed environment. No package changes were made.
- The latest request limited execution to B18. B19 dataset training/comparisons were skipped, not failed. No test evaluation, new segmentation, additional training variants or additional seeds were run.
- Results remain in the new server checkout branch; no Git commit or push was made during this attempt.
- Per-seed timing limitations are stated above; exact process step boundaries are available.

## Checkpoint and artifact locations

Checkpoints (not copied into Git): `/home/yuyf/cs539/b18-tapped-20261205/run/results/B18/checkpoints/`. Smoke outputs: `/home/yuyf/cs539/b18-tapped-20261205/run/smoke-B18/`. Full outputs: `/home/yuyf/cs539/b18-tapped-20261205/run/results/`. Branch result records: `/home/yuyf/cs539/b18-tapped-20261205/checkout/experiments/024-tapped-foods-gpu/results/`. tmux session: `cs539-b18`.

The results include self-test and smoke logs, smoke metrics, the full training console log, environment and command records, all five list metrics/predictions, three fused-feature exports, three paired comparison JSON files, and integrity checks. Checkpoints, raw images, crops and input feature arrays are not included in the result checkout.
