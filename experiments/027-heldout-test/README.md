# 027 — Reserved test evaluation of the fixed B11/B18 system

Status: protocol frozen before the first test prediction; execution records will be added after verification.

## Why this follows experiment 026

The data split was established in November: train fits model parameters, development selects settings and checkpoints, and 506 official test dishes are reserved for final evaluation. Experiment 026 used all 538 development dishes to measure how existing B11/B18 predictions affect C/D recommendations. It did not evaluate the reserved test split.

This experiment keeps the development-selected checkpoints, preprocessing, thresholds, target normalizers and planner settings fixed. It performs new test-image inference and then applies the same downstream replay as 026. There is no model training, checkpoint selection or adjustment based on test outcomes. The primary comparison uses B11 and B18 with the original simulated add-only review protocol. Full-vocabulary automatic/reviewed B18 conditions are separately labelled secondary diagnostics.

## Scope and prior access

The primary result retains all 506 formal test dishes. The historical A audit records a previously viewed photo, `dish_1556575327`, in `group_00775`; it was not assigned to A training/tuning. We therefore also report a sensitivity analysis excluding that entire formal test plate group. The audit cannot establish that no teammate has ever viewed another test photo, so this record does not claim that every test image was completely unseen.

Simulated review supplies ingredient names from annotations, and the historical 65-item candidate menu contains known true ingredients. These results are not fully automatic recognition or measured real-user performance. The training vocabulary and nutrient table remain fixed; unsupported test ingredients are counted rather than added. Downstream evaluation uses one synthetic prior/target profile and the saved December 6 dinner menu, with true consumed dish labels used to score the final recommendation.

The [protocol](protocol.json) specifies the primary/secondary conditions, input/checkpoint hashes, uncertainty calculation, mask fallback, and the rule against tuning on test outcomes. The branch remains `experiment/b18-system-evaluation`; nothing is merged into main.
