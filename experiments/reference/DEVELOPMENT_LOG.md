# Supplementary experiment development log

> Team development log: [docs/development-log.md](../../docs/development-log.md). Overview of all experiments: [README.md](../README.md).

Owner: YifeiDorthy. November 29, 2026, America/Chicago. This experiment-local log supplements the unchanged root development log, matching the owner's experiments-only publication scope.

| Attempt | Outcome / diagnosis | Next action / evidence |
|---|---|---|
| B11 official ViT-B/16 | Reencoded original/crop features FP32; matched B6 training recipe and fresh raw head; 0.2778 +/- 0.0002, lower than B6 0.2996; all primary paired intervals favor B11. | Retain as single-model reference. [013 record](../013-b-clip-vitb16/run-records/B11.md). |
| B11 seed-average | Post-hoc arithmetic mean of the existing three predictions gives 0.2687387; no new training. | Separate from mean individual error; final test and deployment pending. [Ensemble record](../013-b-clip-vitb16/run-records/B11-ensemble.md). |
| B11 error analysis | Severe portion and nutrient-density errors coexist; top 10% of dishes contribute 33.5% of error. Crop retention on 103 annotations is complete; 45 exact archived mask matches only. | Preserve difficult cases and explicit provenance limits. [E1](../015-b-dev-error-analysis/run-records/E1.md). |
| B12 mass-density | Fixed joint factorization plus density auxiliary loss .25; 0.2790 +/- 0.0045, no reliable improvement over B11. Component density accuracy did not translate into improved total nutrition. | Do not replace B11 on this evidence. [014 record](../014-b-mass-density/run-records/B12.md). |
| D1 neighbor controls | One dev-selected example responds more to selected neighbor-strip occlusion than chosen equal-area sham; both fills and all seeds retained. Initial sham corrected by image-only inspection before intervention inference. | No automatic rule or population claim; consider a separately fixed general target-plate study. [D1](../015-b-dev-error-analysis/run-records/D1.md). |
| Record integration | Verbatim code/evidence exported without images, weights or feature arrays. CPU-only numeric verification and scope/source/privacy checks run before commit. | Author-requested main integration completed at 5cec389 on November 29, 2026; independent teammate review is not recorded or claimed. [Summary](RESULTS_SUMMARY.md). |
