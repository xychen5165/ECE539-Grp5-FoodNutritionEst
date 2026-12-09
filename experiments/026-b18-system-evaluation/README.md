# 026 — Nutrition5k intake replay with Gordon meal planning

Status: **Completed development evaluation**. This experiment adds final-output metrics and rule-selected B18 failure cases using existing neural predictions. It does not retrain models or perform fresh image inference.

## Question and fixed setup

Does replacing B11 intake estimates with B18 plus simulated add-only review improve the final recommendations after C/D? How can a nutrient-prediction failure change the planner's actual outcome?

The [protocol](protocol.json) was written before evaluating the outcomes. It uses all 538 formal development dishes (182 inferred plate groups), independently evaluated seeds 0/1/2, and the [existing December 6, 2026 Gordon dinner snapshot](inputs/gordon_2026-12-06_dinner.json). The original fetch timestamp, source URL, and all 56 normalized records are retained. Unchanged D filtering leaves 50 complete foods and 540,375 combinations of 1–3 distinct items at 0.5/1/1.5 servings. No new live-menu request is made.

Each dish is treated as a hypothetical lunch with 75% consumed, following a fixed prior intake of 500 kcal, 25 g protein, 60 g carbohydrate, and 15 g fat. Targets are 2,000 kcal, 100 g protein, carbohydrate 225–325 g, and fat 44–78 g, with a 2,200 kcal ceiling. These are synthetic demonstration settings, not a participant's profile or a dietary prescription. There are no dietary exclusions in this experiment.

Three intake sources feed the same downstream rules:

- **True-intake reference:** stored Nutrition5k labels, available only for evaluation.
- **B11:** the retained direct-regression predictions from experiment 013.
- **B18-auto-adds:** the retained experiment-024 predictions under annotation-derived simulated additions and 65-item menus containing the dish ingredients.

This is a replay from stored neural outputs and their historical original/crop inputs. It is not a fresh A→B image-inference run. In particular, the B18 batch condition differs from the unrestricted proposal path in the single-photo notebook. It does not establish Gordon-photo accuracy or real-user review performance.

## Components and outcome definitions

The evaluator uses the existing **DailyTracker** and **DailyTargets** implementations. For every summary it inserts the fixed prior and photo, verifies the consumed fraction is applied once, repeats the photo upsert, and verifies the ledger still has two records and unchanged totals. Temporary SQLite records are synthetic and are not committed.

An experiment-local candidate bank caches the unchanged D food/portion enumeration and stable tie key. Candidate nutrients are computed in the same order as production D; joint and protein-only scoring use its rules. All menu items are considered. The shared bank is fixed, while the feasible subset can change with perceived intake under the same energy ceiling. Unit tests check ties and non-ok states, and a fixed full-menu case verifies exact top actions and feasible counts against unmodified `plan_from_component_c`. Product C/D code is unchanged.

**Evaluation always uses true intake.** Recommended menu nutrients are added to the C total formed from true photo labels, the same consumed fraction, and the same prior. Thus a recommendation can satisfy the planner's perceived ceiling but exceed the ceiling when recomputed with labels. Menu nutrition is treated as given, and recommended portions are assumed consumed exactly.

The primary final target deviation is D's joint objective evaluated on those true totals: average normalized absolute energy-target deviation, protein shortfall, carbohydrate-range distance, and fat-range distance. Normalizers are 2,000 kcal, 100 g, 275 g, and 61 g respectively. **This is a planning objective, not the normalized nutrient MAE of B11/B18.** We also save energy target gap, nutrient shortfalls/range gaps, true energy-ceiling violations, planner status, and exact item-and-portion agreement with the true-intake decision under the same ranking policy. No non-ok cases are dropped; their recommended meal is zero. This run had no non-ok cases.

Conditional feasible regret compares with the true-intake **joint** reference only when both plans are ok and the evaluated action also satisfies the true ceiling. Other decisions remain in the primary metrics and constraint-violation counts; regret sample sizes are saved per seed.

## Measured results

Prediction-method rows average the outcomes of separately evaluated models; ± is sample SD across their three seed means. Reference rows have no trained seed. Exact agreement is descriptive: different near-tied actions can have very similar scores.

| Intake source | Ranking | True final target deviation ↓ | Energy target gap (kcal) ↓ | True ceiling violations | Exact reference agreement |
|---|---|---:|---:|---:|---:|
| True intake | joint | 0.00086 | 3.82 | 0.00% | 100.00% |
| True intake | protein-only | 0.11283 | 278.52 | 0.00% | 100.00% |
| B11 | joint | 0.01035 ± 0.00017 | 43.46 | 2.04% | 12.14% |
| B11 | protein-only | 0.11106 ± 0.00072 | 261.53 | 0.19% | 41.82% |
| B18 + simulated adds | joint | 0.01020 ± 0.00011 | 43.52 | 2.04% | 15.06% |
| B18 + simulated adds | protein-only | 0.11317 ± 0.00107 | 269.17 | 0.06% | 44.86% |

The B18-minus-B11 joint-policy difference is **−0.000152**, with paired plate-group bootstrap 95% interval **[−0.001297, 0.000992]**. The interval includes zero. With protein-only ranking, the difference is +0.002108, interval [−0.000526, 0.005180]. Neither establishes a conclusive B18 improvement in final recommendation quality in this setup.

Bootstrap uses 1,000 group resamples, RNG seed 539, and the same dishes in both methods. It first averages seed-specific paired outcome differences per dish, then resamples whole plate groups with replacement and computes the dish-weighted mean. It does not treat seeds or repeated scans as independent subjects.

Joint ranking has substantially lower joint-objective deviation than protein-only ranking. It is designed to optimize that objective, so this is a controlled comparison of alignment with the specified targets, not independent evidence of clinical benefit or user preference. The lower-energy protein-only choices also have fewer ceiling violations; the outcomes are not uniformly better under every metric.

Both predicted-intake joint planners have **2.04% true ceiling violations despite 0% perceived violations**. This is direct evidence that errors upstream of C/D can defeat a constraint satisfied using predicted intake. B18's small lower point score is not enough to conclude a downstream improvement.

![Measured downstream outcomes](results/system_comparison.png)

## Concrete failure and contrast cases

The [complete case ranking](results/case_ranking.csv) and [case study tables](results/case_studies.md) retain all selected values and their rules:

- **Primary failure — `dish_1568401090`:** maximum three-seed mean B18-auto-adds normalized nutrient error. True mass/energy/fat are 614 g / 1,158.99 kcal / 73.226 g; B18 means are 502.21 g / 540.76 kcal / 22.233 g. Giving it true mass leaves a diagnostic error of 1.8406 versus 2.1976 originally, so correcting mass alone does not close the composition error. With seed 0 and joint ranking, the true final day becomes **2,433.24 kcal**, above the 2,200 kcal ceiling.
- **Largest regression — `dish_1560370804`:** maximum B18-minus-B11 normalized error. The small-item label is 6 g and 25.134 kcal; B18 means are 34.287 g and 189.582 kcal, compared with B11's 36.445 g and 42.194 kcal. Correct-list and true-mass diagnostics help separately. The actual food suggestions were not saved, so particular wrong suggestions cannot be identified from these CSVs.
- **Success contrast — `dish_1563476463`:** maximum B11-minus-B18 error. B11/B18 mass estimates are nearly equal, but energy is 633.99 / 939.29 kcal versus 1,067.511 true kcal. In seed 0 the B11-driven joint action yields 2,308.13 true daily kcal, versus 2,028.13 for B18. It illustrates composition gains without a mass improvement, not a representative success rate.

Ties in selection are broken by dish ID. These are **post-hoc extreme cases**, not population estimates or a new model-selection rule. All remain in the aggregate results. [Formal metadata flags](results/case_metadata.json) are retained; all three have energy-mismatch and deprecated-ingredient flags equal to zero, which does not guarantee perfect labels.

Source RGBs were inspected locally; URLs, hashes, and cautious visual observations are in [image_review.json](results/image_review.json). Raw images, crops, and masks are not committed. No fresh mask was inspected, so the cases do not prove segmentation failure or neighbouring-food contamination. True-mass rescaling reads labels and is a diagnostic, never a deployable inference method.

![Selected extreme-case nutrient predictions](results/case_comparison.png)

## Reproduce

From a checkout of this branch, use Python 3.10+ and the experiment dependencies:

```bash
python -m pip install -r experiments/026-b18-system-evaluation/requirements.txt
python -m unittest discover -s experiments/026-b18-system-evaluation/code -p 'test_*.py' -v
python experiments/026-b18-system-evaluation/code/evaluate_system.py --output /tmp/b18-system-evaluation-new-run
python experiments/026-b18-system-evaluation/code/verify_saved_results.py --results /tmp/b18-system-evaluation-new-run
python experiments/026-b18-system-evaluation/code/plot_results.py --results /tmp/b18-system-evaluation-new-run
```

Choose an output directory that does not exist. Evaluation needs no weights, raw photos, GPU, network, or final-test file: required predictions, training-derived scale metadata, dev manifest, and menu snapshot are versioned in the repository. Raw RGB access is optional for visual case inspection. Numerical evaluation requires NumPy; Matplotlib is only for plots. These pins describe the executed environment, not the historical neural training environment.

The [run record](run-records/system-replay.md) gives commands, environment, timing, and evidence. [REPORT_ADDITIONS.md](REPORT_ADDITIONS.md) contains report-ready text and a compact results table. The source hashes and exact execution command are in [run_record.json](results/run_record.json).

## Verification and scope

- Four focused tests cover cached/production decision parity including ties and statuses, true-label constraint evaluation, C idempotence/fraction application, and incompatible-label rejection.
- Full-menu parity checked both policies against production D with a fixed 1,900-kcal current-intake case. [verification.json](results/verification.json) records exact actions and feasible count.
- The separate [saved-result verifier](code/verify_saved_results.py) reconstructed all **7,532 unique decision rows** directly from source CSVs and selected menu actions, with **zero score discrepancy**. It checks membership, distinct foods, allowed portions, labels, consumed fraction, and energy-ceiling outcomes. See [independent_verification.json](results/independent_verification.json).
- This is development-only evidence for one synthetic intake context and one historical menu. Models/checkpoints were selected on development data. Bootstrap intervals do not account for prior model selection or all scenario uncertainty.
- Menu nutrients and portion consumption are treated as known; human adherence, real-user review, clinical usefulness, menu-label accuracy, and unrestricted Gordon-photo prediction are not evaluated. No final-test labels were read.

This experiment adds evidence and analysis only. It does not change model parameters, production interfaces, source predictions, formal splits, or the default demo configuration. It was reviewed by the team and merged into main on December 9, 2026.
