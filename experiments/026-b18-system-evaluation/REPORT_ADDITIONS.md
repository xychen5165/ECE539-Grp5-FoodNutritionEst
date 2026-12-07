# Report additions for system evaluation and concrete cases

The following text reports experiment 026. Link its branch snapshot and artifacts in the final report references. It supplements the earlier development results and replaces the statement that no aggregate downstream comparison has been reported. It does not change the unevaluated held-out-test status.

## Evaluation of the final planning output

We replayed all 538 Nutrition5k development dishes (182 inferred plate groups) through the implemented tracker and meal planner using stored B11 and B18 predictions from seeds 0, 1, and 2. We fixed the December 6, 2026 Gordon dinner snapshot, a prior intake of 500 kcal, 25 g protein, 60 g carbohydrate, and 15 g fat, a 75% consumed fraction, and daily targets of 2,000 kcal, 100 g protein, carbohydrate 225–325 g, and fat 44–78 g. D considered 540,375 combinations from 50 complete menu foods, with a 2,200 kcal energy ceiling. We compared its joint and protein-only rankings under matched conditions. C used its actual SQLite aggregation, and an experiment-local cache reproduced D's unchanged candidate and tie-breaking rules, verified against the production planner.

For evaluation, we added each recommended meal's listed nutrients to the prior intake and **true** consumed photo nutrients. The resulting target-deviation score averages normalized energy deviation, protein shortfall, and carbohydrate/fat range distances. It is a planning metric, distinct from the neural normalized nutrient MAE. This prevents a model from receiving a good evaluation merely because its recommendations fit its own incorrect intake estimate.

| Intake estimate | Ranking | True final target deviation | True ceiling violations |
|---|---|---:|---:|
| True labels | Joint | 0.00086 | 0.00% |
| B11 | Joint | 0.01035 ± 0.00017 | 2.04% |
| B18 + simulated additions | Joint | 0.01020 ± 0.00011 | 2.04% |
| True labels | Protein-only | 0.11283 | 0.00% |
| B11 | Protein-only | 0.11106 ± 0.00072 | 0.19% |
| B18 + simulated additions | Protein-only | 0.11317 ± 0.00107 | 0.06% |

Prediction rows average separately evaluated seed outcomes; ± is sample SD across the three seed means, not a confidence interval or an ensemble. B18's joint-policy difference from B11 was −0.000152, with paired plate-group bootstrap 95% interval [−0.001297, 0.000992] from 1,000 resamples. It does not establish a conclusive improvement in final planning quality. Joint ranking better matches its specified multi-nutrient objective, while protein-only ranking has fewer true energy-ceiling violations in this setting. Both predicted-intake joint planners satisfied the ceiling on perceived intake, but violated it in 2.04% of true-label outcomes. Upstream errors therefore propagate through an otherwise functioning tracker/planner.

These are conditional development replays, not fresh image inference or a Gordon-photo test. B18 uses annotation-derived simulated review and candidate menus containing true ingredients. The study fixes one synthetic intake context and assumes listed menu nutrients and recommended consumption are correct. Exact choices are often near-tied, and this experiment does not establish real-user utility or clinical benefit.

## Concrete failure and contrast

We selected cases using rules fixed before inspecting their outcomes and retained all dishes in the aggregate analysis. The primary failure is the dish with the largest three-seed mean B18-auto-adds normalized nutrient error; a success contrast maximizes B11-minus-B18 error. These post-hoc extremes illustrate behavior rather than typical performance.

| Case | Quantity | True | B11 mean prediction | B18 + adds mean prediction |
|---|---|---:|---:|---:|
| Failure: dish_1568401090 | Mass (g) | 614.00 | 507.31 | 502.21 |
| Same dish | Energy (kcal) | 1,158.99 | 563.96 | 540.76 |
| Same dish | Fat (g) | 73.226 | 26.499 | 22.233 |
| Contrast: dish_1563476463 | Mass (g) | 542.00 | 445.55 | 445.12 |
| Same dish | Energy (kcal) | 1,067.51 | 633.99 | 939.29 |
| Same dish | Fat (g) | 50.651 | 29.977 | 43.139 |

Prediction means are shown for compact display, not as a deployed ensemble. In the failure, replacing B18's predicted mass with true mass reduces normalized error from 2.1976 to 1.8406, leaving substantial error; the correct-list condition also still underestimates energy and fat. The problem is therefore not resolved by mass or list correction alone. With seed 0, its joint recommendation brings true daily energy to 2,433.24 kcal, above the 2,200 kcal ceiling. In the contrast case, nearly equal mass estimates lead to very different nutrient estimates: the B11-driven joint recommendation yields 2,308.13 true kcal, compared with 2,028.13 for B18. This shows how composition error can change downstream feasibility.

The largest regression case, dish_1560370804, is a small-item example: true mass/energy are 6 g / 25.134 kcal, versus B18 means 34.287 g / 189.582 kcal. The same estimated mass with the correct-list condition gives 60.234 kcal, while true-mass rescaling also helps. Those diagnostic changes use additional information and are not deployment claims. Source photos were inspected, but the saved nutrient CSVs do not contain proposal lists or masks; they cannot establish a particular omitted food, segmentation fault, or hidden ingredient as the cause.

Evidence: [protocol](protocol.json), [aggregate/per-seed metrics and paired intervals](results/metrics.json), [per-decision records](results/system_outcomes.csv), [case tables and image links](results/case_studies.md), [independent result reconstruction](results/independent_verification.json), and [plots](results/system_comparison.png).
