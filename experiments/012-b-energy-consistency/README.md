# 012 - Energy-consistency soft penalty

Status: Completed on November 28, 2026 (America/Chicago), development only. Records packaged from main `94e6ba0`; no new training or final-test evaluation.

## Question

Does a fixed 0.1 energy penalty improve B9 nutrition prediction?

Keep the B9 model/transform/loss and add 0.1 * SmoothL1(log1p(pred_energy), log1p(4*pred_protein + 4*pred_carb + 9*pred_fat), beta=1.0).

Same canonical 2,135 train / 538 dev split, 182 inferred dev plate groups, original RGB plus the fixed natural predicted-mask crop.

## Measured result

| Condition | Development normalized nutrient MAE, mean +/- sample SD (3 seeds) |
| --- | ---: |
| [B9](../011-b-log-huber/results/B9/metrics.json) | 0.3435 +/- 0.0019 |
| [B4](../006-b-natural-crop/results/B4/metrics.json) | 0.3255 +/- 0.0020 |
| B10 | 0.3428 +/- 0.0025 |

| Seed | Selected epoch | Normalized nutrient MAE |
| --- | ---: | ---: |
| 0 | 19 | 0.3418 |
| 1 | 30 | 0.3409 |
| 2 | 27 | 0.3456 |

B10 had a slightly lower mean than B9 but remained above B8; all three primary paired intervals included zero. The energy gap decreased in two seeds and increased in one. A smaller gap alone is not predictive improvement.

## Paired evidence

Negative candidate-minus-baseline deltas favor the candidate. Each interval uses 1,000 seed-matched paired resamples of 182 dev plate groups, RNG seed 0.

| Comparison | Seed | Normalized MAE delta | Paired 95% interval |
| --- | ---: | ---: | --- |
| B10_minus_B9 | 0 | -0.00346 | [-0.01821, +0.01134] |
| B10_minus_B9 | 1 | -0.00057 | [-0.00769, +0.00681] |
| B10_minus_B9 | 2 | +0.00205 | [-0.01216, +0.01522] |
| B10_minus_B4 | 0 | +0.01640 | [-0.00384, +0.03652] |
| B10_minus_B4 | 1 | +0.01345 | [-0.00257, +0.03193] |
| B10_minus_B4 | 2 | +0.02203 | [+0.00407, +0.04158] |

The primary metric averages four nutrient MAEs divided by their train means. Mass is separate. Physical-unit MAEs, percent-of-dev-mean errors and full precision remain in metrics/comparison JSON.

## Frozen setup

- Cached CLIP feature files stay frozen; no encoder is instantiated or optimized. Head has 74,565 parameters.
- AdamW LR 1e-3, decay 1e-3, dropout .5, batch 32, 30 epochs, seeds 0/1/2; FP32 CPU, one thread.
- Feature standardization fits train only. Lowest dev normalized nutrient MAE selects each checkpoint.
- Fit log1p label means/std on train only, std + 1e-6; equally weighted five-target Huber beta=1.0. Invert with expm1 and clamp minimum zero.
- Fresh seed-matched initialization; this is not additional training from a trained B8/B9 checkpoint. Target/feature transforms are saved in each checkpoint.

## Absolute error tails

| Seed | Target / unit | Median | P90 | P95 |
| --- | --- | ---: | ---: | ---: |
| 0 | mass_g | 29.949 | 107.493 | 148.035 |
| 0 | energy_kcal | 39.421 | 151.078 | 211.264 |
| 0 | protein_g | 3.260 | 20.014 | 26.966 |
| 0 | carbohydrate_g | 3.542 | 14.561 | 19.962 |
| 0 | fat_g | 2.507 | 12.282 | 16.394 |
| 1 | mass_g | 29.018 | 107.225 | 155.371 |
| 1 | energy_kcal | 39.133 | 158.445 | 199.459 |
| 1 | protein_g | 2.960 | 19.640 | 27.537 |
| 1 | carbohydrate_g | 3.689 | 15.122 | 20.052 |
| 1 | fat_g | 2.706 | 12.548 | 20.566 |
| 2 | mass_g | 30.835 | 106.274 | 155.381 |
| 2 | energy_kcal | 40.002 | 152.784 | 210.170 |
| 2 | protein_g | 2.815 | 19.080 | 26.448 |
| 2 | carbohydrate_g | 3.604 | 15.275 | 21.005 |
| 2 | fat_g | 2.851 | 13.453 | 19.940 |

## Energy consistency versus predictive accuracy

Absolute predicted energy gap is |energy - (4*protein + 4*carbohydrate + 9*fat)| in kcal. The separately predicted energy is never overwritten.

| Seed | B9 mean gap | B10 mean gap | B9 median gap | B10 median gap |
| --- | ---: | ---: | ---: | ---: |
| 0 | 13.815 | 15.760 | 8.070 | 10.440 |
| 1 | 15.863 | 14.325 | 9.902 | 8.555 |
| 2 | 18.322 | 15.576 | 11.596 | 10.002 |

The coefficient 0.1 was frozen before execution. Consistency is a soft relation; lower gap does not establish lower nutrient MAE.

## Evidence and reproduction

- [Frozen protocol](protocol.json), [B10 run record](run-records/B10.md), [commands](RUN.md).
- [Metrics](results/B10/metrics.json), [epoch log](results/B10/training_log.csv), and three dish/group-keyed prediction CSVs.
- [Paired comparison](comparison-012.json), [environment](environment-012.json), [external artifacts](artifact-manifest-012.json).
- [Verbatim code snapshots](code/README.md), [packaging provenance](packaging.json), [numerical verification](checks/verification.json).
- Model weights, raw RGB/crops and feature arrays remain outside Git. Original hashes/paths are retained; obtain approved access from the project owner.
- No synthetic Colab notebook was added for these terminal/server runs; RUN.md is the command-line entry guide.

## Limits

Development was used for checkpoint selection. These records do not establish final-test generalization. Original execution SHAs are historical provenance, not new execution claims for this packaging branch.

Primary adjacent baselines use the same server runtime; historical B4 runtime differs. Gate/tail/energy diagnostics were not used for checkpoint selection.

Teammate review and publication remain pending. This branch intentionally changes only experiments/; shared implementation and root development-log files remain as main.

![B10 learning curves](learning_curves.png)
