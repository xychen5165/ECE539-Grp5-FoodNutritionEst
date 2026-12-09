# 027 — Reserved test evaluation of the fixed B11/B18 system

Status: **completed and independently verified on December 8, 2026**. All 506 test dishes were retained. This is evaluation of fixed models, not another training run. Results were produced on `experiment/b18-system-evaluation` and merged into main on December 9, 2026.

## Why this follows experiment 026

The data split was established in November: train fits model parameters, development selects settings and checkpoints, and 506 official test dishes are reserved for final evaluation. Experiment 026 used all 538 development dishes to measure how existing B11/B18 predictions affect C/D recommendations. It did not evaluate the reserved test split.

This experiment keeps the development-selected checkpoints, preprocessing, thresholds, target normalizers and planner settings fixed. It performs new test-image inference and then applies the same downstream replay as 026. There is no model training, checkpoint selection or adjustment based on test outcomes. The primary comparison uses B11 and B18 with the original simulated add-only review protocol. Full-vocabulary automatic/reviewed B18 conditions are separately labelled secondary diagnostics.

## Scope and prior access

The primary result retains all 506 formal test dishes. The historical A audit records a previously viewed photo, `dish_1556575327`, in `group_00775`; it was not assigned to A training/tuning. We therefore also report a sensitivity analysis excluding that entire formal test plate group. The audit cannot establish that no teammate has ever viewed another test photo, so this record does not claim that every test image was completely unseen.

Simulated review supplies ingredient names from annotations, and the historical 65-item candidate menu contains known true ingredients. These results are not fully automatic recognition or measured real-user performance. The training vocabulary and nutrient table remain fixed; unsupported test ingredients are counted rather than added. Downstream evaluation uses one synthetic prior/target profile and the saved December 6 dinner menu, with true consumed dish labels used to score the final recommendation.

The [protocol](protocol.json) specifies the primary/secondary conditions, input/checkpoint hashes, uncertainty calculation, mask fallback, and the rule against tuning on test outcomes. The protocol was committed at `1b9e298fc23262ca0a47897e08811f1501828f14`, followed by evaluator/preflight commit `2f0cc9247dce235d6a92f53b8a959dbe9ab5b5eb`, before the first test prediction. `027` is an experiment record number, not a new model named B27.

## Test nutrition results

The primary metric averages the four nutrient MAEs divided by their respective **training** means. It is not accuracy or mean per-dish percentage error. Mass is separate. Values below average three separately evaluated seeds; ± is the sample SD of the three seed scores, not a confidence interval or an ensemble result.

| Condition | Normalized nutrient MAE ↓ | kcal MAE | Mass g | Protein g | Carb g | Fat g |
|---|---:|---:|---:|---:|---:|---:|
| B11: matched RGB baseline | 0.2799 ± 0.0056 | 57.05 | 36.07 | 5.05 | 5.57 | 4.22 |
| **B18 + simulated additions: primary, menu65** | **0.2627 ± 0.0082** | **59.02** | **33.60** | **4.47** | **5.05** | **4.00** |
| B18 correct supported list: assisted reference | 0.2461 ± 0.0059 | 55.61 | 33.60 | 4.03 | 4.95 | 3.70 |
| B18 automatic proposals: menu65 | 0.5164 ± 0.0080 | 107.77 | 33.60 | 9.31 | 8.49 | 8.86 |
| B18 full-vocabulary proposals: secondary | 0.5107 ± 0.0140 | 105.53 | 33.60 | 9.60 | 8.49 | 8.48 |
| B18 full-vocabulary + simulated additions: secondary | 0.2722 ± 0.0058 | 60.06 | 33.60 | 4.83 | 5.21 | 4.08 |

The primary B18-minus-B11 difference is **−0.01717**, a **6.1% lower point estimate**, with paired plate-group bootstrap 95% interval **[−0.03575, 0.00095]**. The interval includes zero: the test does not establish a reliable improvement. The protein, carbohydrate and fat point errors are lower, but **calorie MAE is higher**. Mass is fixed across the B18 list conditions, not necessarily equal to B11's mass prediction. The historical development scores remain B11 0.2778 and B18 + additions 0.2555; they are distinct measurements on different dishes.

The correct-list reference has a larger reduction (paired interval [−0.05527, −0.01406]), but supplies more annotation-derived information and was not promoted to the primary result after testing. Full-vocabulary add-only review has delta −0.00769, interval [−0.02657, 0.01146]. Automatic recognition remains weak under both candidate conditions. Complete values, per-seed metrics, paired intervals and list assumptions are in [neural metrics](results/neural/metrics.json).

![Historical dev and fresh test nutrient errors](results/figures/neural_dev_test.png)

## Test downstream outcomes

We reused experiment 026's fixed scenario: 75% consumption, a synthetic prior of 500 kcal / 25 g protein / 60 g carbohydrate / 15 g fat, targets of 2,000 kcal / 100 g protein / carbohydrate 225–325 g / fat 44–78 g, and a 2,200 kcal daily ceiling. The same December 6 Gordon dinner snapshot supplies 50 complete foods and 540,375 allowed actions. Joint and protein-only policies use the same feasible candidates. Final outcomes are scored with **true consumed dish nutrients plus the selected menu nutrients**, not the estimated intake used to choose a meal.

| Intake source | Ranking | True final target deviation ↓ | Energy gap kcal ↓ | True ceiling violations |
|---|---|---:|---:|---:|
| True labels: reference | Joint | 0.00083 | 3.76 | 0.00% |
| B11 | Joint | 0.00992 ± 0.00064 | 43.17 | 1.58% |
| B18 + simulated additions | Joint | 0.01015 ± 0.00096 | 44.74 | 2.90% |
| True labels: reference | Protein-only | 0.11207 | 274.86 | 0.00% |
| B11 | Protein-only | 0.10818 ± 0.00133 | 248.40 | 0.59% |
| B18 + simulated additions | Protein-only | 0.11167 ± 0.00071 | 258.52 | 0.79% |

The primary joint-policy difference is **+0.000222**, paired 95% interval **[−0.000888, 0.001375]**. B18's point estimate is slightly worse, with no clear difference. Under the secondary protein-only policy, the difference is +0.003488 [0.000629, 0.006507], favoring B11 on the true joint objective. This is a policy-specific secondary finding, not a claim about every planning context. See [system metrics](results/system/metrics.json) and [per-decision outcomes](results/system/system_outcomes.csv).

Neither predicted-intake planner violated its perceived ceiling. However, there were **24/1,518** true ceiling violations for B11 joint ranking and **44/1,518** for B18, affecting 12 and 22 distinct dishes respectively. These are descriptive rates over dish × seed decisions, not independent user trials. Each true violation involved underestimated logged energy. The [propagation check](results/audit/error_propagation_verification.json) verifies that true minus perceived final kcal equals the upstream intake error. Lower average normalized nutrient MAE therefore does not guarantee better discrete meal choices or true ceiling compliance. This test provides **no evidence of improved downstream recommendations from B18**.

![True planning deviations and ceiling violations](results/figures/heldout_system_outcomes.png)

## Data limitations and sensitivity

All 506 dishes and 204 inferred plate groups remain in the primary result; none triggered the predeclared full-frame crop fallback. Six dishes contain unsupported ingredient names (`bread`, `tuna salad`); these account for 1,186 g in the metadata. We kept these dishes and did not expand or refit the 191-item vocabulary. Inferred groups may still miss repeated plates.

The predeclared prior-access sensitivity excludes the previously viewed `group_00775`, leaving **505 dishes / 203 groups**. The primary neural delta is −0.01690 [−0.03459, 0.00086]; the joint-planning delta is +0.000224 [−0.000891, 0.001359]. Both still include zero. The qualitative conclusion is unchanged. [Independent sensitivity reconstruction](results/audit/sensitivity_verification.json) passed. A single synthetic profile, one saved menu, annotation-derived assistance, and known true ingredients in menu65 limit generalization; neither this evaluation nor the photo demonstration measures weighed Gordon-photo accuracy or real-user benefit. Test results must not be used for further model selection while still being described as an independent final test.

## Audit and runtime

Seven synthetic guards passed. Before testing, three dev masks/crops matched historical hashes and 16 dev predictions matched exactly. The [independent verifier](results/audit/independent_verification.json) reconstructed **9,108 neural prediction rows** and **7,084 unique planning decisions**, including IDs, truths, menu membership, portions, ledger arithmetic, aggregate metrics and paired intervals; metric discrepancies were zero. [Protected weight hashes](results/audit/protected_weights.json) were unchanged. No formal test stage failed or required rerunning.

The server run lasted approximately **9 min 15 sec**, including **5 min 26 sec** to download/prepare the 506 RGBs and SAM crops, **2 min 48 sec** for the neural stage (159.7 sec inside the evaluator), and **59 sec** for C/D replay. GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition. Actual runtime package versions are recorded in [environment.json](results/audit/environment.json); an earlier probe accidentally used system Python and is preserved separately as `environment_probe_system_python.json`. That probe was not the evaluation environment. [Stage commands and timestamps](results/audit/status.json), [run record](run-records/heldout-test.md), and [report additions](REPORT_ADDITIONS.md) retain provenance.

## Fast verification without a GPU

From the repository root, NumPy alone is enough to reconstruct the saved results. This verifies the reported measurements from stored predictions; it does not claim to rerun image inference.

```bash
python experiments/027-heldout-test/code/verify_results.py \
  --neural experiments/027-heldout-test/results/neural \
  --system experiments/027-heldout-test/results/system
python experiments/027-heldout-test/checks/verify_sensitivity.py \
  --neural experiments/027-heldout-test/results/neural \
  --system experiments/027-heldout-test/results/system
python experiments/027-heldout-test/checks/verify_error_propagation.py \
  --system experiments/027-heldout-test/results/system
```

## Reproduce

Run from the repository root with the recorded CUDA PyTorch/OpenCLIP environment and Segment Anything installed. The existing project setup instructions provide official SAM/CLIP bases and the selected team decoder/checkpoints; large weights and raw photos are not stored in this experiment directory. Use the exact development-selected checkpoints named by protocol hashes, the original Nutrition5k `dish_metadata_cafe1.csv`, and an existing CLIP base cache.

```bash
python -m unittest discover -s experiments/027-heldout-test/code -p 'test_heldout.py' -v
python experiments/027-heldout-test/code/run_evaluation.py \
  --run-root /path/to/a/new/heldout-run \
  --sam /path/to/sam_vit_b_01ec64.pth \
  --decoder /path/to/food_decoder_no_prompt.pt \
  --metadata /path/to/dish_metadata_cafe1.csv \
  --b11-dir /path/to/B11/checkpoints \
  --b18-dir /path/to/B18/checkpoints \
  --clip-cache /path/to/official_clip_cache
```

The run root must not exist. Image preparation downloads the 506 official overhead RGBs, runs the fixed image-only SAM, and records original/mask/crop hashes and boxes. Model inference evaluates all three seeds and all predeclared list conditions. The runner independently reconstructs the neural metrics, performs the same C/D replay as 026, verifies selected actions and true-label outcomes, checks all weight files remain unchanged, and exports figures. Per-stage logs, exact commands, status, and verification are retained. This command performs evaluation only; it has no optimizer or training stage.

The dev-only preflight records verify exact SAM/crop parity on three historical dev dishes and checkpoint-prediction parity on 16 dev dishes before final testing. The source manifest fixes all evaluation files before test inference. The recorded initial protocol commit predates the first test prediction.
