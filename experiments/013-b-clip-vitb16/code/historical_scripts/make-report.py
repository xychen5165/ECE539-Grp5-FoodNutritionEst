from pathlib import Path
import csv,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent;run=root/'run';out=run/'report';out.mkdir(exist_ok=True)
assert json.loads((run/'status.json').read_text())['stage']=='B11_finished'
assert json.loads((run/'verification.json').read_text())['status']=='passed'
m=json.loads((run/'results/B11/metrics.json').read_text());b=json.loads(Path('/home/yuyf/cs539/b6-run-20261122/results/B6/metrics.json').read_text());c=json.loads((run/'comparison.json').read_text())
mean=m['summary']['normalized_nutrient_mae_mean'];base=b['summary']['normalized_nutrient_mae_mean'];delta=mean-base;relative=(base-mean)/base*100
rows=[]
for seed in (0,1,2):
 s=str(seed);x=m['per_seed'][s];y=b['per_seed'][s];p=c['comparisons']['B11_minus_B6'][s];lo,hi=p['paired_plate_bootstrap_95ci']
 rows.append({'seed':seed,'B6_best_epoch':y['best_epoch'],'B11_best_epoch':x['best_epoch'],'B6_normalized_nutrient_mae':y['dev']['normalized_nutrient_mae'],'B11_normalized_nutrient_mae':x['dev']['normalized_nutrient_mae'],'paired_delta_from_csv':p['normalized_nutrient_mae_delta'],'paired_ci_low':lo,'paired_ci_high':hi,'CI_excludes_zero_favorably':hi<0})
with (out/'comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['# B11: official CLIP ViT-B/16 versus B6','', 'Owner: YifeiDorthy. Server-only experiment.','',f'Execution source: `{m["code_commit"]}`. All 21 tests, input checks, frozen/update checks, checkpoint reloads and independent numeric verification passed.','',f'B6 mean normalized nutrient MAE: **{base:.6f}** (sample SD {b["summary"]["normalized_nutrient_mae_std"]:.6f}).',f'B11 mean normalized nutrient MAE: **{mean:.6f}** (sample SD {m["summary"]["normalized_nutrient_mae_std"]:.6f}).',f'B11 minus B6: **{delta:+.6f}**; relative error reduction **{relative:+.2f}%**. These summary means use rounded per-seed metrics; paired deltas below are recomputed from retained CSVs.','', '| Seed | B6 | B11 | B11 best epoch | Paired B11-B6 delta | 95% group-bootstrap CI |','|---|---:|---:|---:|---:|---|']
for r in rows:lines.append(f'| {r["seed"]} | {r["B6_normalized_nutrient_mae"]:.4f} | {r["B11_normalized_nutrient_mae"]:.4f} | {r["B11_best_epoch"]} | {r["paired_delta_from_csv"]:+.6f} | [{r["paired_ci_low"]:+.6f}, {r["paired_ci_high"]:+.6f}] |')
lines+=['','Paired intervals resample the same 182 plate groups across 538 dev dishes, 1,000 draws with bootstrap seed 0. Negative values favor B11. Each interval is conditional on a trained seed; it does not summarize training-seed uncertainty.','', '| Target | B6 mean MAE | B11 mean MAE | B11-B6 |','|---|---:|---:|---:|']
for target in m['target_order']:
 a=np.mean([b['per_seed'][str(s)]['dev']['mae'][target] for s in (0,1,2)]);v=np.mean([m['per_seed'][str(s)]['dev']['mae'][target] for s in (0,1,2)])
 lines.append(f'| {target} | {a:.4f} | {v:.4f} | {v-a:+.4f} |')
lines+=['','## Interpretation and limits','','The headline score averages energy/protein/carbohydrate/fat MAE after dividing by training-set means; mass MAE is reported separately. It is not per-dish percentage error or accuracy.','', 'The experiment changes the official pretrained encoder package (ViT-B/32 to ViT-B/16), including its weights. It does not isolate patch size alone. B/32 frozen features were historically extracted in Colab; B/16 features were freshly extracted FP32 on this server. Images, natural crops, train/dev split, prediction head, optimizer, loss, warmup and tuning budget match B6. Fresh B6 initial head parameters were reconstructed per seed, not loaded from trained B6 models.','', 'Selection uses development results across 30 epochs, and this is one of multiple exploratory development experiments. No final-test images or labels were read. A final untouched test is still required.','', 'Check `../comparison.json` for the secondary B4 comparison and `../verification.json` for independently recomputed results. Full logs and checkpoints remain on the server. There are no Git remotes on this source and no publication or local project repository update was performed.','']
(out/'README.md').write_text('\n'.join(lines))
fig,axes=plt.subplots(1,3,figsize=(13,3.8),sharey=True)
for ax,seed in zip(axes,(0,1,2)):
 for condition,folder,color in [('B6',Path('/home/yuyf/cs539/b6-run-20261122/results/B6'),'#64748b'),('B11',run/'results/B11','#2563eb')]:
  data=[r for r in csv.DictReader((folder/'training_log.csv').open()) if int(r['seed'])==seed]
  ax.plot([int(r['epoch']) for r in data],[float(r['dev_normalized_nutrient_mae']) for r in data],label=condition,color=color)
 ax.axvline(3,ls=':',color='#94a3b8');ax.set(title=f'Seed {seed}',xlabel='Epoch');ax.grid(alpha=.2);ax.legend()
axes[0].set_ylabel('Development normalized nutrient MAE');fig.suptitle('B11 ViT-B/16 vs B6 ViT-B/32 — lower is better');fig.tight_layout();fig.savefig(out/'development-curves.png',dpi=170);plt.close(fig)
summary={'status':'completed','B6_mean':base,'B11_mean':mean,'mean_delta':delta,'relative_error_reduction_percent':relative,'seeds':rows,'final_test_accessed':False,'local_project_or_GitHub_modified':False}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
