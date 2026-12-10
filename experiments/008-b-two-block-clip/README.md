# 008 - Two-block CLIP adaptation

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: Completed on November 22, 2026 (America/Chicago), development only. Records packaged from main `94e6ba0`; no new training or final-test evaluation.

## Question

Does adapting two visual blocks improve the last-block B5 model?

Visual blocks 10 and 11, post-LN and projection trainable; other visual parameters and the text tower frozen.

Same canonical 2,135 train / 538 dev split, 182 inferred dev plate groups, original RGB plus the fixed natural predicted-mask crop.

## Measured result

| Condition | Development normalized nutrient MAE, mean +/- sample SD (3 seeds) |
| --- | ---: |
| [B5](../007-b-partial-clip-finetune/results/B5/metrics.json) | 0.3169 +/- 0.0048 |
| [B4](../006-b-natural-crop/results/B4/metrics.json) | 0.3255 +/- 0.0020 |
| B6 | 0.2996 +/- 0.0017 |

| Seed | Selected epoch | Normalized nutrient MAE |
| --- | ---: | ---: |
| 0 | 30 | 0.3003 |
| 1 | 24 | 0.2976 |
| 2 | 29 | 0.3008 |

B6 improved over B5 and B4 in all three seed-matched comparisons; all six paired intervals were below zero. The historical B5/B4 Colab runtime differs from the B6 server runtime.

## Paired evidence

Negative candidate-minus-baseline deltas favor the candidate. Each interval uses 1,000 seed-matched paired resamples of 182 dev plate groups, RNG seed 0.

| Comparison | Seed | Normalized MAE delta | Paired 95% interval |
| --- | ---: | ---: | --- |
| B6_minus_B4 | 0 | -0.02517 | [-0.03805, -0.01237] |
| B6_minus_B4 | 1 | -0.02985 | [-0.04135, -0.01881] |
| B6_minus_B4 | 2 | -0.02274 | [-0.03443, -0.01153] |
| B6_minus_B5 | 0 | -0.01595 | [-0.02643, -0.00676] |
| B6_minus_B5 | 1 | -0.01490 | [-0.02606, -0.00445] |
| B6_minus_B5 | 2 | -0.02114 | [-0.03192, -0.01143] |

The primary metric averages four nutrient MAEs divided by their train means. Mass is separate. Physical-unit MAEs, percent-of-dev-mean errors and full precision remain in metrics/comparison JSON.

## Frozen setup

- Same dual-view head (66,309 parameters), train-mean-scaled five-target L1, AdamW; head LR 1e-3, visual LR 1e-5, decay 1e-3, dropout .5.
- Batch 8 / accumulation 4; 30 epochs, first three head-only; FP16 autocast/scaler; seeds 0/1/2. Best dev epoch selected per seed.
- Train-only per-view feature standardization; frozen SAM/crop definition. One shared visual encoder processes both RGB views.
- Single physical GPU 0; actual Linux/Python/PyTorch/CUDA/package versions recorded in the environment file.

## Evidence and reproduction

- [Frozen protocol](protocol.json), [B6 run record](run-records/B6.md), [commands](RUN.md).
- [Metrics](results/B6/metrics.json), [epoch log](results/B6/training_log.csv), and three dish/group-keyed prediction CSVs.
- [Paired comparison](comparison-008.json), [environment](environment-008.json), [external artifacts](artifact-manifest-008.json).
- [Verbatim code snapshots](code/README.md), [packaging provenance](packaging.json), [numerical verification](checks/verification.json).
- Model weights, raw RGB/crops and feature arrays remain outside Git. Original hashes/paths are retained; obtain approved access from the project owner.
- No synthetic Colab notebook was added for these terminal/server runs; RUN.md is the command-line entry guide.

## Limits

Development was used for checkpoint selection. These records do not establish final-test generalization. Original execution SHAs are historical provenance, not new execution claims for this packaging branch.

B5/B4 ran in Colab; B6 used the recorded server environment. The measured comparison does not isolate adaptation depth from all runtime differences.

Teammate review and publication remain pending. This branch intentionally changes only experiments/; shared implementation and root development-log files remain as main.

![B6 learning curves](learning_curves.png)
