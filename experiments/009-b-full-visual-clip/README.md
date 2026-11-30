# 009 - Full visual CLIP fine-tuning

Status: Completed on November 28, 2026 (America/Chicago), development only. Records packaged from main `94e6ba0`; no new training or final-test evaluation.

## Question

Does full visual adaptation improve the selected B6 design?

All 87,849,216 visual parameters trainable after warmup; the text tower stays frozen. Visual LR reduced to 1e-6 as declared.

Same canonical 2,135 train / 538 dev split, 182 inferred dev plate groups, original RGB plus the fixed natural predicted-mask crop.

## Measured result

| Condition | Development normalized nutrient MAE, mean +/- sample SD (3 seeds) |
| --- | ---: |
| [B6](../008-b-two-block-clip/results/B6/metrics.json) | 0.2996 +/- 0.0017 |
| [B4](../006-b-natural-crop/results/B4/metrics.json) | 0.3255 +/- 0.0020 |
| B7 | 0.2994 +/- 0.0018 |

| Seed | Selected epoch | Normalized nutrient MAE |
| --- | ---: | ---: |
| 0 | 30 | 0.3011 |
| 1 | 24 | 0.2997 |
| 2 | 28 | 0.2975 |

B7 was numerically almost identical to B6. All three B7-B6 paired intervals included zero, so the small lower mean is not a reliable improvement. The B7 eligibility gate passed through B6 before execution.

## Paired evidence

Negative candidate-minus-baseline deltas favor the candidate. Each interval uses 1,000 seed-matched paired resamples of 182 dev plate groups, RNG seed 0.

| Comparison | Seed | Normalized MAE delta | Paired 95% interval |
| --- | ---: | ---: | --- |
| B7_minus_B6 | 0 | +0.00088 | [-0.01085, +0.01290] |
| B7_minus_B6 | 1 | +0.00205 | [-0.01020, +0.01565] |
| B7_minus_B6 | 2 | -0.00332 | [-0.01663, +0.01049] |
| B7_minus_B4 | 0 | -0.02429 | [-0.04168, -0.00449] |
| B7_minus_B4 | 1 | -0.02780 | [-0.04026, -0.01503] |
| B7_minus_B4 | 2 | -0.02606 | [-0.03892, -0.01177] |

The primary metric averages four nutrient MAEs divided by their train means. Mass is separate. Physical-unit MAEs, percent-of-dev-mean errors and full precision remain in metrics/comparison JSON.

## Frozen setup

- Same dual-view head (66,309 parameters), train-mean-scaled five-target L1, AdamW; head LR 1e-3, visual LR 1e-6, decay 1e-3, dropout .5.
- Batch 8 / accumulation 4; 30 epochs, first three head-only; FP16 autocast/scaler; seeds 0/1/2. Best dev epoch selected per seed.
- Train-only per-view feature standardization; frozen SAM/crop definition. One shared visual encoder processes both RGB views.
- Single physical GPU 0; actual Linux/Python/PyTorch/CUDA/package versions recorded in the environment file.
- A train-only one-batch memory check passed at batch 8 before B7 smoke/dev scoring; no OOM fallback was needed. Fresh official CLIP initialization preserves the independent 30-epoch budget.

## Evidence and reproduction

- [Frozen protocol](protocol.json), [B7 run record](run-records/B7.md), [commands](RUN.md).
- [Metrics](results/B7/metrics.json), [epoch log](results/B7/training_log.csv), and three dish/group-keyed prediction CSVs.
- [Paired comparison](comparison-009.json), [environment](environment-009.json), [external artifacts](artifact-manifest-009.json).
- [Verbatim code snapshots](code/README.md), [packaging provenance](packaging.json), [numerical verification](checks/verification.json).
- Model weights, raw RGB/crops and feature arrays remain outside Git. Original hashes/paths are retained; obtain approved access from the project owner.
- No synthetic Colab notebook was added for these terminal/server runs; RUN.md is the command-line entry guide.

## Limits

Development was used for checkpoint selection. These records do not establish final-test generalization. Original execution SHAs are historical provenance, not new execution claims for this packaging branch.

B7 and B6 used matching server dependencies/GPU; B7 changes visual depth and its prescribed visual LR together. Historical B4 runtime differs.

Teammate review and publication remain pending. This branch intentionally changes only experiments/; shared implementation and root development-log files remain as main.

![B7 learning curves](learning_curves.png)
