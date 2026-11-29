"""Finalize descriptive server-only B11 report and independent aggregation checks."""
from pathlib import Path
import csv,json,hashlib,subprocess
import numpy as np
root=Path('/home/yuyf/cs539/b11-clip-vitb16-20261129');p=root/'error-analysis-20261129'
x=json.loads((p/'analysis.json').read_text());cases=list(csv.DictReader((p/'visual_review_cases.csv').open()))
rows=list(csv.DictReader((p/'per_dish_errors.csv').open()));byid={r['dish_id']:r for r in rows}
notes=[]
for r in cases:
    d=r['dish_id'];note='Main visible food appears retained. No obvious loss of a major portion; exact pixel coverage cannot be established visually.'
    if d=='dish_1562691538':note='Main white food remains, but neighboring-plate food is visible on the left of the crop. Candidate confound; causal impact is untested.'
    if d in ['dish_1558725193','dish_1563567663']:note+=' Tiny peripheral items and exact edge coverage are uncertain.'
    notes.append({'dish_id':d,'plate_group':r['plate_group'],'selection':r['selection'],'observation':note,'major_visible_food_loss_observed':False,'neighboring_plate_food_in_crop_observed':d=='dish_1562691538','not_a_ground_truth_pass_fail_label':True})
(p/'visual-review-notes.json').write_text(json.dumps({'n_cases':20,'n_distinct_groups':20,'observations':notes},indent=2)+'\n')
x.update(visual_review_pending=False,visual_review_cases=20,visual_review_distinct_groups=20)
(p/'analysis.json').write_text(json.dumps(x,indent=2)+'\n')
a=x['annotated_dev_segmentation'];m=x['mass_diagnostic'];ens=json.loads((p/'ensemble-diagnostic.json').read_text())
L=['# B11 development error analysis','','Owner: YifeiDorthy. Server-only descriptive analysis. No training, new model inference, test access, or GitHub publication.','',
'## Findings','',
'The residual errors include both portion-size and nutrient-composition failures. Crop omission is not established as the dominant problem. One reviewed regression includes neighboring-plate food in its crop. These are observations, not causal attribution.','',
f'From retained prediction CSVs, B11 scores {x["B11_raw_score_mean_across_seeds"]:.6f} versus B6 {x["B6_raw_score_mean_across_seeds"]:.6f}. Differences from 0.2778/0.2996 are rounding. Averaging absolute errors over seeds, 298 dishes improve and 240 worsen. Ranking uses mean absolute error across seeds, not the error of their ensemble.','',
'## Concentration of error','','| Worst fraction | Dishes | Plate groups | Share of total error |','|---|---:|---:|---:|']
for r in x['error_concentration']:L.append(f'| {r["fraction_requested"]:.0%} | {r["n_dishes"]} | {r["n_groups"]} | {r["share_total_error"]:.1%} |')
L+=['','These subsets are selected by dev error. Removing them would change the evaluation population, not improve the model. Repeated scans within plate groups are correlated.','',
'## Target errors','','| Target | B6 MAE | B11 MAE | B11 MAE / training mean | B11 signed bias |','|---|---:|---:|---:|---:|']
for r in x['target_metrics']:L.append(f'| {r["target"]} | {r["B6_MAE"]:.3f} | {r["B11_MAE"]:.3f} | {r["B11_normalized_MAE"]:.3f} | {r["mean_signed_error"]:+.3f} |')
L+=['','Fat has the largest normalized error (0.349), followed by protein (0.283). The headline averages four nutrients and excludes mass. This is not per-dish percentage error.','',
'## Portion size','','Mass bins use training-set quartiles: 94, 184 and 311 g.','',
'| Bin | Dishes | B11 score | B6 score | Mean true mass | Mean predicted mass |','|---|---:|---:|---:|---:|---:|']
for r in x['strata']:
    if r['stratum']=='true_mass_training_quartiles':L.append(f'| {r["bin"]} | {r["n_dishes"]} | {r["B11_normalized_nutrient_mae"]:.4f} | {r["B6_normalized_nutrient_mae"]:.4f} | {r["mean_true_mass_g"]:.1f} g | {r["mean_predicted_mass_g_across_seeds"]:.1f} g |')
L+=['','The largest stratum averages 438.7 g true versus 395.3 g predicted; the smallest averages 58.2 versus 69.5 g. This is consistent with prediction-range compression. With this fixed-training-mean normalization, larger absolute targets naturally have more influence; these strata do not establish worse relative accuracy for large meals. No cause such as loss function or sample imbalance has been isolated.','',
'In the high-fat tail (above the training 90th percentile), average true/predicted fat is 45.4/32.6 g. For the high-protein tail it is 61.4/46.3 g.','',
'## Concrete examples','','Values shown are predictions averaged across seeds for illustration.','',
'| Dish | True / predicted mass | True / predicted energy | Observation |','|---|---|---|---|']
for d,note in [('dish_1563476577','Mass and nutrients substantially underestimated.'),('dish_1568401090','Mass error alone does not explain the roughly halved energy.'),('dish_1566501153','Mass is close; fat is 83.8/30.4 g, indicating a composition failure.'),('dish_1562691538','Regression with neighboring-plate food visible in crop; causal effect untested.')]:
    r=byid[d];L.append(f'| {d} | {float(r["true_mass_g"]):.0f}/{float(r["pred_mean_mass_g"]):.0f} g | {float(r["true_energy_kcal"]):.0f}/{float(r["pred_mean_energy_kcal"]):.0f} kcal | {note} |')
L+=['','No label has been declared incorrect or changed. Extreme plate groups warrant provenance review before any cleaning decision; dev outliers must not be removed to improve scores.','',
'## Segmentation and crop evidence','',
f'All 103 annotated dev images ({a["n_plate_groups"]} groups) retain 100% of annotated food pixels inside the current crop bbox. This measures crop retention, not SAM mask IoU or background purity, and covers this subset rather than all 538 images.','',
'Only 45/103 archived mask PNGs exactly match the SHA256 in the crop handoff. Their recomputed metrics match the retained segmentation results; all 45 pass the old criterion, with mean IoU 0.9709. Hash mismatch does not prove pixel differences, but the other 58 versions cannot be equated without further provenance. No pass/fail causal comparison is available. This annotated dev subset previously selected the SAM checkpoint, so it is not an independent segmentation test.','',
'Visual review covers 20 distinct plate groups: 12 high-error cases, 4 additional regressions and 4 additional improvements. No obvious loss of a major visible portion was observed. One crop includes neighboring-plate food; tiny edge coverage is uncertain in some cases. These qualitative notes are not segmentation ground truth. Contact sheets show original plus red bbox on the left, crop on the right.','',
'## Label-assisted diagnostic','',
f'Multiply each retained nutrient prediction by true_mass / predicted_mass: mean score becomes {m["oracle_mass_rescaled_score_mean"]:.6f}, versus {m["B11_raw_mean_score"]:.6f}. **This uses true dev mass. It is not deployable, a trained-model result, or a guaranteed gain.** It motivates testing portion information while showing residual composition error. Error cancellation prevents interpreting the change as an additive causal attribution.','',
'## Other descriptive checks','',
'Ingredient-count scores are 0.1234 (1), 0.2134 (2-3), 0.3398 (4-6), and 0.3638 (7+). Count means metadata entries, not separately visible objects. It correlates with size and calories, so this does not isolate complexity as a cause.','',
'26 existing energy_mismatch_flag dishes score 0.3903 versus 0.2721 for the other 512. A flag warrants review, not automatic relabeling. The largest displayed failures have flag 0.','',
f'A post-hoc mean of the three existing B11 predictions scores {ens["ensemble_seed_mean_score"]:.6f} on dev, versus {ens["average_individual_seed_score"]:.6f} for the average individual model. This is a different predictor and must be reported separately. No extra training or test evaluation was performed.','',
'## Next controlled experiments to consider','',
'1. Preserve B11. Audit severe plate groups and neighboring-food crops without changing dev labels or membership based on model error.','2. Test explicit mass and per-gram nutrient-density prediction using training labels only; predict both from RGB at inference, keeping splits, tuning budget and output metrics fixed. The oracle motivates this experiment, not its expected result.','3. If changing crop rules, test general neighboring-plate rejection against the original crop baseline. Existing evidence does not show that mask tuning alone solves the nutrition errors.','4. Evaluate seed-average predictions as a separately named condition if desired, retaining seed-level results.','',
'## Files and provenance','',
'CSV files retain all 538 dish errors, target summaries, strata, concentration and plate groups. `annotated_dev_segmentation_join.csv` contains all 103 annotation joins with explicit mask-provenance status. `visual-review-notes.json` records observations. `analysis.json`, `provenance.json`, and `verification.json` retain numeric evidence and checks. Permanent artifacts and scripts remain on the server, outside the frozen execution source.','',
'Images: public [Google Nutrition5k dataset](https://github.com/google-research-datasets/Nutrition5k), under the Creative Commons V4.0 license linked by its official README. All 20 review RGBs were checked byte-for-byte (SHA256) against the official public bucket; see `public-image-provenance.json`. Temporary review copies were inspected outside local Git repositories. No local project or GitHub changes were made.','']
(p/'README.md').write_text('\n'.join(L))
# Independently recompute per-dish scores and concentration from the retained table.
T=['mass_g','energy_kcal','protein_g','carbohydrate_g','fat_g'];y=np.array([[float(r['true_'+t]) for t in T] for r in rows]);scale=np.array([x['train_target_means'][t] for t in T]);v=[]
for seed in (0,1,2):
    pred=np.array([[float(r[f'pred_seed{seed}_'+t]) for t in T] for r in rows]);v.append(np.abs(pred[:,1:]-y[:,1:])/scale[1:])
score=np.mean(v,axis=(0,2));np.testing.assert_allclose(score,[float(r['B11_normalized_error_mean_across_seeds']) for r in rows],rtol=0,atol=1e-12)
for r in x['error_concentration']:np.testing.assert_allclose(np.sort(score)[::-1][:r['n_dishes']].sum()/score.sum(),r['share_total_error'],rtol=0,atol=1e-12)
for name in ['true_mass_training_quartiles','true_energy_training_quartiles','ingredient_count','energy_mismatch_flag','deprecated_ingredient_flag']:assert sum(r['n_dishes'] for r in x['strata'] if r['stratum']==name)==538
ann=list(csv.DictReader((p/'annotated_dev_segmentation_join.csv').open()));assert len(ann)==103 and all(float(r['crop_bbox_ground_truth_food_coverage'])==1 for r in ann)
assert len(notes)==20 and len({r['plate_group'] for r in notes})==20
assert not subprocess.check_output(['git','status','--porcelain'],cwd=root/'source',text=True).strip()
assert not subprocess.check_output(['git','remote'],cwd=root/'source',text=True).strip()
verification={'status':'passed','all_538_dish_scores_recomputed':True,'all_strata_partition_538':True,'concentration_recomputed':True,'all_103_annotation_joins_checked':True,'visual_review_distinct_groups':20,'execution_source_clean':True,'final_test_accessed':False,'training_or_new_inference_performed':False,'github_publication_performed':False}
(p/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
manifest={str(f.relative_to(root)):{'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'bytes':f.stat().st_size} for f in [root/'analyze-errors.py',Path(__file__),*sorted(p.iterdir())] if f.is_file() and f.name!='artifact-manifest.json'}
(p/'artifact-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(verification,indent=2));print('Report:',p/'README.md')
