# Experiment 024: B19 depth and food-list follow-up

B19 completed for seeds 0, 1 and 2, 30 epochs each. The training script and registered settings were unchanged. The B18 numerical results, checkpoints, logs and existing run notes were preserved. B18's original RUN_NOTES.md describes the earlier B18-only request; this file records the subsequently authorized B19 run.

All results are development evidence (538 dishes, 182 inferred plate groups). No test-split evaluation, new segmentation, extra variants, extra seeds, tuning or ensembles were run. No Git commit, push, pull request or merge was performed.

## Outcome

| Run / list | 3-seed mean ± sample SD |
| --- | --- |
| B11 | 0.2778 ± 0.0002 |
| B15 | 0.2705 ± 0.0008 |
| B16 | 0.2685 ± 0.0006 |
| B18 | 0.2365 ± 0.0043 |
| B19 | 0.2309 ± 0.0041 |
| B19-auto | 0.5186 ± 0.0376 |
| B19-auto-adds | 0.2532 ± 0.0050 |
| B19-menu65 | 0.4993 ± 0.0044 |
| B19-all | 0.5358 ± 0.0090 |

The metric is the average of four nutrient MAEs (energy, protein, carbohydrate and fat), each divided by its training mean. Mass is separate. These are means of individual seed scores, not scores from an ensemble and not per-dish percentage error.

Tapped uses annotated visible ingredients to simulate correct user confirmation; auto-adds uses annotations to simulate user additions of missed foods. Both include user information. All 14 hidden-type ingredients are offered on every plate. The menu65 candidate list is simulated from Nutrition5k and includes the plate ingredients; it is not a live Gordon menu. Auto uses that simulated candidate menu. The all condition offers all 191 training ingredients. These are five inference lists on the tapped-trained model, not five separately trained models.

## Interpretation

B19 tapped scores 0.2309 ± 0.0041, compared with B15 at 0.2705 and B16 at 0.2685. All three seed-matched 95% intervals are below zero for each registered reference. The user-list-assisted condition improves under this development protocol. The list is simulated from true visible ingredients; this does not establish better photo-only accuracy or superiority over published Nutrition5k test results.

B18 tapped scores 0.2365. B19 has a lower point mean by approximately 2.4%, with mean mass MAE changing from 37.101 g to 34.563 g and energy MAE from 53.163 kcal to 51.086 kcal. No additional paired B19-versus-B18 comparison was run, so statistical significance for that difference is not claimed.

Automatic B19 lists score 0.5186, compared with 0.5153 for B18-auto and 0.2778 for B11. A median of one visible food is kept, with true-visible-food recall of 22.3–26.6%; depth has not resolved the recognition bottleneck. Auto-adds has a lower point mean of 0.2532, but the prescribed B19 paired tests concern tapped only, so no statistical claim is made for the other lists. Menu65 and all-list inference also perform poorly. The same checkpoint gives the same mass across list modes; the large changes are in nutrient composition.

## Best checkpoints and paired comparisons

| Seed | Best epoch | Tapped dev score | Reported seed duration (s) |
| --- | --- | --- | --- |
| 0 | 19 | 0.2319 | 571.317 |
| 1 | 27 | 0.2344 | 574.869 |
| 2 | 16 | 0.2263 | 573.514 |

Paired plate-group bootstrap: 1,000 resamples, bootstrap seed 0, seed-matched saved predictions. Difference = B19 minus reference; negative values favor B19.

| Reference | Seed | Difference | 95% interval | Interval below zero |
| --- | --- | --- | --- | --- |
| B15 | 0 | -0.0376 | [-0.0608, -0.0169] | True |
| B15 | 1 | -0.0368 | [-0.0623, -0.0152] | True |
| B15 | 2 | -0.0444 | [-0.0686, -0.022] | True |
| B16 | 0 | -0.0373 | [-0.0597, -0.0153] | True |
| B16 | 1 | -0.034 | [-0.056, -0.0133] | True |
| B16 | 2 | -0.0417 | [-0.0653, -0.0195] | True |

## Per-target absolute errors

Mean of the three seed MAEs, retaining the precision in the stored metrics.

| Run / list | Mass (g) | Energy (kcal) | Protein (g) | Carbohydrate (g) | Fat (g) |
| --- | --- | --- | --- | --- | --- |
| B11 | 37.011 | 57.330 | 5.214 | 4.903 | 4.436 |
| B15 | 34.048 | 53.964 | 5.035 | 4.908 | 4.350 |
| B16 | 36.513 | 54.658 | 4.824 | 4.854 | 4.401 |
| B18 | 37.101 | 53.163 | 4.182 | 4.215 | 3.712 |
| B19 | 34.563 | 51.086 | 4.157 | 4.067 | 3.642 |
| B19-auto | 34.563 | 104.734 | 10.212 | 8.374 | 8.577 |
| B19-auto-adds | 34.563 | 56.755 | 4.530 | 4.219 | 4.137 |
| B19-menu65 | 34.563 | 98.814 | 10.210 | 8.484 | 7.817 |
| B19-all | 34.563 | 103.917 | 10.438 | 10.094 | 8.198 |

## Automatic food-list statistics

| Seed | Median visible items kept | Fraction true visible items found | Fraction kept items that are true |
| --- | --- | --- | --- |
| 0 | 1.0 | 0.2233 | 0.5347 |
| 1 | 1.0 | 0.2511 | 0.5192 |
| 2 | 1.0 | 0.266 | 0.4874 |

## Matched conditions and integrity

Result-branch base `4cabd8f4e0859da4868381bb0cebaccdbc14659f`; restored B11 source base `94249505a0853cef0494b183ef976c11ec246384`; result branch `024-tapped-foods-results`.

Same original RGB and fixed natural predicted-mask crops, 2,135 train and 538 dev dishes, and the formal B11 ViT-B/16 feature arrays. B19 adds the registered 16 depth values through a 16→32 branch, producing 160 fused dimensions. Training-only statistics fit missing-depth imputation, normalization, target scaling, ingredient vocabulary and per-gram nutrient values. The output predicts mass and ingredient shares restricted by the list; nutrients are grams multiplied by the fixed per-gram table.

Settings: batch 8, four accumulation steps, AdamW, head LR 0.001, CLIP LR 0.00001, weight decay 0.001, dropout 0.5, 30 epochs, three head-only warmup epochs. After warmup, CLIP visual blocks 10/11, post-LN and projection are trainable. The original B11 final layer is unused. Loss is normalized five-target L1 + 0.1 × share cross-entropy + presence BCE. The food-presence classifier receives detached fused features. All stored frozen/updated parameter checks and checkpoint-reload checks passed.

| File | SHA-256 |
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
| self_test_reused | `0f0887ca75a21592dce2f6a3087a0ecf1b9ca689875aed23e33bc147a719f679` |

Protected existing files: 195 before / 195 after, unchanged = True. This includes B11, B13 and 021 run folders, B18 run/smoke outputs and all pre-existing B18 result records in this checkout. Original inputs and cached CLIP weights also remain unchanged. Detailed snapshots are in `/home/yuyf/cs539/b18-tapped-20261205/audit/b19`.

## Environment and commands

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

CUDA visibility was restricted to device 0. PYTHONDONTWRITEBYTECODE=1 prevents bytecode changes, and HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1 avoid unexpected model downloads. No packages were installed, upgraded or removed. Paired comparisons used the same Python executable.

The fixed self-test had already passed for both B18 and B19. The same script/input hashes were verified before this follow-up, so that result was reused rather than rerun. It checks 16 depth values, 191 ingredients, 14 hidden-type ingredients, median list length 18, menu size 65, fused sizes 128/160, decreasing losses and gradient isolation. A new B19 GPU smoke run was performed.

### smoke-B19

Working directory: `/home/yuyf/cs539/b18-tapped-20261205/source`. Start UTC: `2026-12-05T20:12:41.215010+00:00`. Finish UTC: `2026-12-05T20:13:45.401003+00:00`. Exit code: 0.

```bash
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b18_tapped.py --variant B19 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b18-tapped-20261205/checkout/data/splits/train_dev_depth_features.csv --output-root /home/yuyf/cs539/b18-tapped-20261205/run/smoke-B19 --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --epochs 1 --warmup-epochs 0 --seeds 0
```

### full-B19

Working directory: `/home/yuyf/cs539/b18-tapped-20261205/source`. Start UTC: `2026-12-05T20:13:45.402390+00:00`. Finish UTC: `2026-12-05T20:42:44.137631+00:00`. Exit code: 0.

```bash
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b18_tapped.py --variant B19 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b18-tapped-20261205/checkout/data/splits/train_dev_depth_features.csv --output-root /home/yuyf/cs539/b18-tapped-20261205/run/results --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --epochs 30 --warmup-epochs 3 --seeds 0 1 2
```

### paired_B19_vs_B15

Working directory: `/home/yuyf/cs539/b18-tapped-20261205/checkout`. Start UTC: `2026-12-05T20:42:44.141854+00:00`. Finish UTC: `2026-12-05T20:42:45.321661+00:00`. Exit code: 0.

```bash
/home/yuyf/cs539/b6-env/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/024-tapped-foods-gpu/results/B19 experiments/021-depth-combinations/results/B15
```

### paired_B19_vs_B16

Working directory: `/home/yuyf/cs539/b18-tapped-20261205/checkout`. Start UTC: `2026-12-05T20:42:45.321984+00:00`. Finish UTC: `2026-12-05T20:42:46.507978+00:00`. Exit code: 0.

```bash
/home/yuyf/cs539/b6-env/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/024-tapped-foods-gpu/results/B19 experiments/021-depth-combinations/results/B16
```

## Per-seed timing evidence (UTC)

| Seed | First epoch start estimate | Final epoch completion observed | Features written |
| --- | --- | --- | --- |
| 0 | 2026-12-05T20:13:55.244577+00:00 | 2026-12-05T20:22:53.197759+00:00 | 2026-12-05T20:23:26.560913+00:00 |
| 1 | 2026-12-05T20:23:29.257043+00:00 | 2026-12-05T20:32:30.496475+00:00 | 2026-12-05T20:33:04.123983+00:00 |
| 2 | 2026-12-05T20:33:06.936600+00:00 | 2026-12-05T20:42:07.007643+00:00 | 2026-12-05T20:42:40.449048+00:00 |

The unchanged script does not log seed-initialization boundaries. First-epoch start is estimated from observed completion minus its recorded duration; it excludes initialization. Epoch completion timestamps are observed console times; feature-write timestamps are filesystem modification times. Exact process-step times are recorded in commands_B19.json. No exact seed-process start/end claim is made.

## Warnings, failures, retries and deviations

- The prior fixed self-test was reused because it covers B19 and script/input hashes are unchanged. The B19 smoke and full runs each ran once.
- The installed timm environment emitted its existing models.layers deprecation FutureWarning; no package or script change was made.
- The reused self-test record includes a tensor-to-scalar assertion warning; the assertion passed. That warning was from the earlier self-test, not a newly run B19 test.
- No training settings or input files were changed. Any orchestration/connection issues are recorded separately; no hidden code fix or extra experiment was performed.
- B18 records were preserved. New B19-specific logs, command/environment records and notes use separate filenames. The historical B18 RUN_NOTES.md was not overwritten.
- Result records remain in the server checkout. No Git commit/push or external publication was performed.
- No claim is made of outperforming the Nutrition5k paper: these are dev results with additional user-list information and a different protocol.

## Artifact locations

Full checkpoints (not copied into Git): `/home/yuyf/cs539/b18-tapped-20261205/run/results/B19/checkpoints/`. Full outputs: `/home/yuyf/cs539/b18-tapped-20261205/run/results/B19*`. Smoke outputs: `/home/yuyf/cs539/b18-tapped-20261205/run/smoke-B19/`. Result checkout: `/home/yuyf/cs539/b18-tapped-20261205/checkout/experiments/024-tapped-foods-gpu/results/`. Audit records: `/home/yuyf/cs539/b18-tapped-20261205/audit/b19/`. tmux session: `cs539-b19`.

Stored records include all five list metrics and three-seed dev predictions, three small fused-feature exports, the full training log and console output, smoke metrics/log, environment and command records, the two prescribed paired comparisons and protected-file checks. Checkpoints, raw images, crops and original B11 feature arrays are excluded. The repository-wide ignore rule excludes .npz by default; explicitly include only the three requested small feature exports if a later publication is authorized.
