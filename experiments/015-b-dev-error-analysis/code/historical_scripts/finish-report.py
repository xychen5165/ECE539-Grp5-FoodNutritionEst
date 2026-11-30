"""Finalize B12 and the separate neighboring-food sensitivity diagnosis."""
from pathlib import Path
import csv,json,hashlib,subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/yuyf/cs539/b12-mass-density-20261129');BASE=Path('/home/yuyf/cs539/b11-clip-vitb16-20261129')
run=ROOT/'run';assert json.loads((run/'status.json').read_text())['stage']=='B12_finished'
assert json.loads((run/'verification.json').read_text())['status']=='passed'
out=ROOT/'report';out.mkdir(exist_ok=True)
m=json.loads((run/'results/B12/metrics.json').read_text());b=json.loads((BASE/'run/results/B11/metrics.json').read_text());c=json.loads((run/'comparison.json').read_text())
base=b['summary']['normalized_nutrient_mae_mean'];score=m['summary']['normalized_nutrient_mae_mean'];change=score-base
d=json.loads((ROOT/'neighbor-diagnostic/results.json').read_text());assert d['status']=='completed'
assert all(v['passed'] and v['n_dev_reproduced']==538 for v in d['native_baseline_reload_checks'].values())
L=['# B12 mass-density experiment and D1 neighboring-food diagnosis','','Owner: YifeiDorthy. Server-only.','',
f'B12 execution source: `{m["code_commit"]}`. All 24 tests, data checks, checkpoint reloads, frozen/update checks and independent metric recomputation passed.','',
f'B11 mean normalized nutrient MAE: **{base:.6f}** (sample SD {b["summary"]["normalized_nutrient_mae_std"]:.6f}).',
f'B12 mean normalized nutrient MAE: **{score:.6f}** (sample SD {m["summary"]["normalized_nutrient_mae_std"]:.6f}).',
f'B12 minus B11: **{change:+.6f}**. Relative error reduction: **{(base-score)/base*100:+.2f}%**. Negative deltas favor B12. These means use rounded per-seed metrics.','',
'## Treatment and controls','',
'B12 predicts positive mass and four positive per-gram nutrient densities jointly, then multiplies its own predicted mass by densities to form nutrient totals. Real mass is never supplied at inference. Supervision is the original five normalized total L1 plus fixed 0.25 four-density L1; training labels alone define density targets and scales. This condition combines factorization and auxiliary supervision and does not isolate their individual effects.','',
'Same B11 inputs/crops, ViT-B/16 weights, train/dev split, train-only feature normalization, raw head initial parameters, 66,309 head parameters, last-two-block trainable subset, optimizer, dropout and tuning budget: seeds 0/1/2, 30 epochs with 3 head-only, batch 8 / accumulation 4. All settings were frozen before formal training. The original model was preserved.','',
'## Paired development comparison','',
'| Seed | B11 | B12 | B12 best epoch | Delta from CSV | Paired 95% group-bootstrap CI |','|---|---:|---:|---:|---:|---|']
rows=[]
for s in (0,1,2):
    a=m['per_seed'][str(s)];z=b['per_seed'][str(s)];r=c['comparisons']['B12_minus_B11'][str(s)];lo,hi=r['paired_plate_bootstrap_95ci']
    L.append(f'| {s} | {z["dev"]["normalized_nutrient_mae"]:.4f} | {a["dev"]["normalized_nutrient_mae"]:.4f} | {a["best_epoch"]} | {r["normalized_nutrient_mae_delta"]:+.6f} | [{lo:+.6f}, {hi:+.6f}] |')
    rows.append({'seed':s,'B11':z['dev']['normalized_nutrient_mae'],'B12':a['dev']['normalized_nutrient_mae'],'delta':r['normalized_nutrient_mae_delta'],'ci_low':lo,'ci_high':hi})
L+=['','Intervals resample 182 dev plate groups, retaining all 538 dishes, with 1,000 bootstrap draws and random seed 0. They are conditional on each trained seed, not training-seed confidence intervals. This is exploratory repeated dev evaluation; no final-test data were accessed.','',
'## Physical target MAE','',
'| Target | B11 | B12 | B12-B11 |','|---|---:|---:|---:|']
mae={}
for t in m['target_order']:
    old=float(np.mean([b['per_seed'][str(s)]['dev']['mae'][t] for s in (0,1,2)]));new=float(np.mean([m['per_seed'][str(s)]['dev']['mae'][t] for s in (0,1,2)]));mae[t]={'B11':old,'B12':new,'delta':new-old};L.append(f'| {t} | {old:.4f} | {new:.4f} | {new-old:+.4f} |')
density={}
for j,t in enumerate(m['target_order'][1:]):
    baseline_density_mae=[]
    for s in (0,1,2):
        rr=list(csv.DictReader((BASE/f'run/results/B11/dev_predictions_seed{s}.csv').open()))
        true=np.array([float(r['true_'+t])/float(r['true_mass_g']) for r in rr]);pred=np.array([float(r['pred_'+t])/float(r['pred_mass_g']) for r in rr])
        baseline_density_mae.append(float(np.abs(pred-true).mean()))
    density[t]={'B11_induced_density_MAE':float(np.mean(baseline_density_mae)),'B12_density_MAE':float(np.mean([m['per_seed'][str(s)]['dev_density_mae'][t] for s in (0,1,2)]))}
L+=['','## Per-gram density diagnostic','','This secondary diagnostic uses true densities only for evaluation. B11 density is induced by predicted nutrient total / predicted mass. It is not the headline total-nutrient metric.','','| Nutrient per g | B11 density MAE | B12 density MAE |','|---|---:|---:|']
for t,v in density.items():L.append(f'| {t} / g | {v["B11_induced_density_MAE"]:.6f} | {v["B12_density_MAE"]:.6f} |')
T=m['target_order'];train_rows=list(csv.DictReader((ROOT/'source/data/splits/train.csv').open()));dev_rows=list(csv.DictReader((ROOT/'source/data/splits/dev.csv').open()))
train=np.array([[float(r[t]) for t in T] for r in train_rows]);truth=np.array([[float(r[t]) for t in T] for r in dev_rows]);cuts=np.quantile(train[:,0],[.25,.5,.75]);bins=np.digitize(truth[:,0],cuts,right=True);strata=[]
for name,folder in [('B11',BASE/'run/results/B11'),('B12',run/'results/B12')]:
    ps=[]
    for s in (0,1,2):
        rr=list(csv.DictReader((folder/f'dev_predictions_seed{s}.csv').open()));assert [r['dish_id'] for r in rr]==[r['dish_id'] for r in dev_rows];ps.append(np.array([[float(r['pred_'+t]) for t in T] for r in rr]))
    err=np.abs(np.array(ps)-truth)
    for k in range(4):
        ii=bins==k;strata.append({'model':name,'mass_training_quartile':k+1,'n_dishes':int(ii.sum()),'score':float((err[:,ii,1:]/train.mean(0)[1:]).mean()),'mass_MAE':float(err[:,ii,0].mean()),'energy_MAE':float(err[:,ii,1].mean())})
with (out/'mass-strata-diagnostic.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(strata[0]));w.writeheader();w.writerows(strata)
L+=['','## Descriptive portion strata','','Same training-mass cutoffs (94, 184 and 311 g), no subgroup tuning. Density MAE averages per-gram errors equally; whole-dish errors also depend on portion size, error signs and correlations. Improved component MAEs alone do not guarantee an improved product. These strata are descriptive and the headline still includes every dev dish.','','| Mass stratum | Dishes | B11 score | B12 score |','|---|---:|---:|---:|']
for k in (1,2,3,4):
    old=next(r for r in strata if r['model']=='B11' and r['mass_training_quartile']==k);new=next(r for r in strata if r['model']=='B12' and r['mass_training_quartile']==k);L.append(f'| Q{k} | {old["n_dishes"]} | {old["score"]:.4f} | {new["score"]:.4f} |')
L+=['','The headline is the average energy/protein/carbohydrate/fat MAE divided by respective training means. Mass is reported separately. This is not per-dish MAPE or accuracy.','',
'## D1: neighboring-food sensitivity, separate from B12','',
'One earlier dev-selected failure (`dish_1562691538`) has 96 g and 49.92 kcal ground truth. Retained B11 checkpoints were replayed on all 538 dev dishes for each seed before interventions; maximum absolute differences from retained rounded CSVs are below 0.001.','',
'Manual image-only ROIs were visually checked before intervention inference: neighbor strip [0,150,90,420] and equal-area non-food sham [110,150,200,420]. Both are 90x270 pixels and lie fully in the existing crop. An initial proposed sham overlapped small target-food bits; it was corrected before any intervention inference, with the amendment recorded outside the immutable B12 source. Two fixed fill colors and original-only/crop-only/both interventions were retained. No nutrition label located the ROIs.','',
'| Fill RGB | Variant | Predicted mass (g) | Predicted energy (kcal) | Per-dish normalized error |','|---|---|---:|---:|---:|']
for r in d['mean_across_seeds']:L.append(f'| {r["fill"]} | {r["variant"]} | {r["pred_mass_g"]:.2f} | {r["pred_energy_kcal"]:.2f} | {r["normalized_nutrient_error"]:.4f} |')
L+=['','Rows average three seed-specific predictions/errors. Both neighbor removal and sham occlusion change the prediction; background geometry and appearance remain confounds. This supports sensitivity to surrounding image content in this selected case, not an automatic crop solution or a population-level nutrition gain. Original and crop branches both show sensitivity. A general neighboring-plate rule would require a separately fixed method and broader evaluation.','',
'## Files, limits and scope','',
'`run/results/B12/` retains checkpoints, totals and density prediction CSVs, metrics and 90 training-log rows. `run/comparison.json` includes B11 and B6 paired comparisons. `run/environment.json` fingerprints the clean execution source, protocol, inputs and dependencies. `neighbor-diagnostic/` retains its fixed protocol provenance, baseline reload checks, all seed/variant predictions and edited inputs. `neighbor-protocol.json` records the pre-inference ROI amendment.','',
'This is a project-specific RGB-only mass/density adaptation, not a reproduction of the architectures or depth/volume experiments in [Nutrition5k sections 4.3–4.4](https://arxiv.org/html/2103.03375v1). Its oracle-ground-truth-mass results cannot be substituted for B12 predicted-mass scores.','',
'No test labels/images were accessed, no dev outcomes were used to change this frozen training recipe, and no local project Git repository or GitHub publication was performed. Permanent code, models and reports remain on the server.','']
(out/'README.md').write_text('\n'.join(L))
with (out/'paired-seed-summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,axes=plt.subplots(1,3,figsize=(13,3.8),sharey=True)
for ax,s in zip(axes,(0,1,2)):
    for name,folder,color in [('B11',BASE/'run/results/B11','#64748b'),('B12',run/'results/B12','#2563eb')]:
        data=[r for r in csv.DictReader((folder/'training_log.csv').open()) if int(r['seed'])==s]
        ax.plot([int(r['epoch']) for r in data],[float(r['dev_normalized_nutrient_mae']) for r in data],label=name,color=color)
    ax.axvline(3,ls=':',color='#94a3b8');ax.set(title=f'Seed {s}',xlabel='Epoch');ax.grid(alpha=.2);ax.legend()
axes[0].set_ylabel('Development normalized nutrient MAE');fig.suptitle('B12 predicted mass x density vs B11 direct totals');fig.tight_layout();fig.savefig(out/'development-curves.png',dpi=170);plt.close(fig)
summary={'status':'completed','B11_mean':base,'B12_mean':score,'B12_minus_B11':change,'relative_error_reduction_percent':(base-score)/base*100,
    'paired_seeds':rows,'physical_target_MAE':mae,'density_MAE':density,'neighbor_diagnostic_complete':True,'final_test_accessed':False,'local_project_or_GitHub_modified':False}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT/'source',text=True).strip()
assert not subprocess.check_output(['git','remote'],cwd=ROOT/'source',text=True).strip()
manifest={str(p.relative_to(ROOT)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in [Path(__file__),ROOT/'neighbor-diagnostic.py',ROOT/'neighbor-protocol.json',ROOT/'neighbor-roi-preview-final.jpg',*sorted(out.iterdir()),*sorted((ROOT/'neighbor-diagnostic').rglob('*')),run/'comparison.json',run/'verification.json',run/'environment.json'] if p.is_file() and p.name!='artifact-manifest.json'}
(out/'artifact-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(summary,indent=2))
