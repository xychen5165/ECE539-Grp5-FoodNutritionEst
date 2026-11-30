# B11-seed-average - Post-hoc three-model prediction average

Status: Completed diagnostic, no new training.

## Question and setup

- Contributor: YifeiDorthy; analysis/packaging date November 29, 2026, America/Chicago.
- Question: What is the dev error of an unweighted arithmetic mean of the three existing B11 predictions?
- Sources: B11 execution SHA 94249505a0853cef0494b183ef976c11ec246384, selected seed checkpoints 0/1/2 (epochs 21/26/29). No extra epoch, target fitting, model selection or tuned ensemble weight.
- Same 538 IDs/groups/labels; aggregate output vectors in physical units. Training means define normalization. NumPy-only CSV aggregation; no new GPU/model inference.
- Exact reproduction: [RUN.md](../RUN.md) portable verifier; [source hashes and full metadata](../results/ensemble/metrics.json).
- Metric/units: same four-nutrient normalized MAE; physical MAEs and a plate-group bootstrap interval in metrics. Not per-dish MAPE.

## Evidence

- [Full-precision mean predictions](../results/ensemble/dev_predictions_mean.csv), [metrics](../results/ensemble/metrics.json), [original diagnostic](../checks/original-ensemble-diagnostic.json).
- All three source prediction hashes recorded; new mean CSV and score are independently recomputed without loading weights or test data.

## Outcome and interpretation

Development normalized nutrient MAE **0.2687386660**, lower than the 0.2778 average individual-model error. These average errors and averaged predictions are different quantities. This is the best computed predictor among the retained development comparisons, not a newly trained single model or an independently confirmed test result. Deployment would use all three checkpoints, remain outside current app code, and require its own latency/test validation.
