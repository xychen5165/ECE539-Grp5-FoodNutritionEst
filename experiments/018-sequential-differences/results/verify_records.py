import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

repo=Path(sys.argv[1]);out=repo/'experiments/018-sequential-differences/results';run=out/'B14'
d=json.loads((run/'metrics.json').read_text());b=json.loads((repo/'experiments/013-b-clip-vitb16/results/B11/metrics.json').read_text())
assert d['status']=='completed' and set(d['per_seed'])=={'0','1','2'}
assert (d['n_train'],d['n_dev'],d['n_train_pairs'],d['n_train_pairs_food_added'],d['n_dev_pairs'],d['n_ingredients'])==(2135,538,2312,2312,356,191)
assert d['script_sha256']=='9a29b0fe03953881cf0f1cf1251588808a5a06f4797bcd43a24d1e1cffbc7c1c'
assert d['code_commit']=='94249505a0853cef0494b183ef976c11ec246384'
assert d['parameter_counts']['selected_visual']==14570496
assert d['model']=='ViT-B-16'
assert d['inputs_sha256']['pairs']=='1bffefc4154216adababcecbfffd252834dd020af1681f3c19c420830aa408b8'
assert d['inputs_sha256']['metadata']=='881df31f27c2343d0ce219964527e0796f6ddadd60701ce6840fa801e8c2a960'
for key in ['original','crop']:assert d['inputs_sha256'][key]==b['inputs_sha256'][key]
for key,value in dict(epochs=30,warmup_epochs=3,batch_size=8,accumulation_steps=4,head_lr=.001,clip_lr=.00001,weight_decay=.001,workers=2,seeds=[0,1,2],difference_weight=.3,added_weight=.1,pairs_per_step=8).items():assert d['settings'][key]==value,(key,d['settings'][key],value)
targets=d['target_order'];means=np.array([d['train_mean'][t] for t in targets])
train=list(csv.DictReader((repo/'data/splits/train.csv').open()))
train_rows={r['dish_id']:r for r in train}
source_pairs=list(csv.DictReader((repo/'data/splits/train_sequence_pairs.csv').open()))
saved_pairs=list(csv.DictReader((run/'pairs.csv').open()))
assert len(source_pairs)==len(saved_pairs)==2312
assert len({r['chain'] for r in source_pairs})==503
assert [(r['before_dish_id'],r['after_dish_id']) for r in source_pairs]==[(r['before_dish_id'],r['after_dish_id']) for r in saved_pairs]
for r in saved_pairs:
    assert r['food_added']=='1'
    assert train_rows[r['before_dish_id']]['plate_group']==train_rows[r['after_dish_id']]['plate_group']==r['plate_group']
logs=list(csv.DictReader((run/'training_log.csv').open()));assert len(logs)==90
details={}
for seed,entry in d['per_seed'].items():
    assert entry['checkpoint_reload_verified'] is True and all(v is True for v in entry['parameter_checks'].values())
    assert entry['initial_branch_sha256_B6_recipe']==b['per_seed'][seed]['initial_head_sha256']
    rows=list(csv.DictReader((run/f'dev_predictions_seed{seed}.csv').open()))
    baseline=list(csv.DictReader((repo/f'experiments/013-b-clip-vitb16/results/B11/dev_predictions_seed{seed}.csv').open()))
    assert len(rows)==len(baseline)==538
    assert [(r['dish_id'],r['plate_group']) for r in rows]==[(r['dish_id'],r['plate_group']) for r in baseline]
    assert len({r['dish_id'] for r in rows})==538 and len({r['plate_group'] for r in rows})==182
    truth=np.array([[float(r[f'true_{t}']) for t in targets] for r in rows])
    ref_truth=np.array([[float(r[f'true_{t}']) for t in targets] for r in baseline]);np.testing.assert_array_equal(truth,ref_truth)
    pred=np.array([[float(r[f'pred_{t}']) for t in targets] for r in rows]);assert np.isfinite(pred).all() and (pred>=0).all()
    score=float((np.abs(pred-truth)/means)[:,1:].mean());assert abs(score-entry['dev']['normalized_nutrient_mae'])<.000051
    order=sorted(range(len(rows)),key=lambda i:(rows[i]['plate_group'],int(rows[i]['dish_id'].replace('dish_',''))))
    pairs=np.array([(x,y) for x,y in zip(order,order[1:]) if rows[x]['plate_group']==rows[y]['plate_group']])
    assert len(pairs)==356
    diff=pred[pairs[:,1]]-pred[pairs[:,0]];true_diff=truth[pairs[:,1]]-truth[pairs[:,0]]
    change=100*np.abs(diff-true_diff).mean(axis=0)/means
    for t,v in zip(targets,change):assert abs(v-entry['dev_pairs']['change_error_pct_of_mean'][t])<.051,(seed,t,v)
    lighter=100*float(np.mean(diff[:,0]<0));ambiguous=100*float(np.mean(np.abs(diff[:,0])<=.001))
    assert abs(lighter-entry['dev_pairs']['after_predicted_lighter_pct'])<=.051+ambiguous
    sl=[r for r in logs if r['seed']==seed]
    assert [int(r['epoch']) for r in sl]==list(range(1,31))
    assert [r['phase'] for r in sl]==['head_warmup']*3+['partial_clip']*27
    best=next(r for r in sl if int(r['epoch'])==entry['best_epoch'])
    assert float(best['dev_normalized_nutrient_mae'])<=min(float(r['dev_normalized_nutrient_mae']) for r in sl)+.000001
    details[seed]={'recomputed_normalized_nutrient_mae':score,'reported_normalized_nutrient_mae':entry['dev']['normalized_nutrient_mae'],'best_epoch':entry['best_epoch'],'recomputed_after_predicted_lighter_pct':lighter,'recomputed_change_error_pct_of_mean':dict(zip(targets,map(float,change)))}
scores=np.array([s['dev']['normalized_nutrient_mae'] for s in d['per_seed'].values()])
assert abs(scores.mean()-d['summary']['normalized_nutrient_mae_mean'])<1e-12
assert abs(scores.std(ddof=1)-d['summary']['normalized_nutrient_mae_std'])<1e-12
self_test=json.loads((out/'self-test.log').read_text())
for k,v in {'self_test':'passed','pairs':2312,'pairs_with_food_added':2312,'chains':503,'n_ingredients':191}.items():assert self_test[k]==v
smoke=json.loads((out/'smoke_metrics.json').read_text());assert smoke['status']=='completed' and set(smoke['per_seed'])=={'0'}
assert smoke['per_seed']['0']['checkpoint_reload_verified'] is True
assert all(v is True for v in smoke['per_seed']['0']['parameter_checks'].values())
server=json.loads((out/'server_validation.json').read_text());assert server['status']=='passed' and server['protected_files_unchanged']>=532
result={'status':'passed','same_dev_ids_groups_labels_as_B11':True,'same_feature_hashes_and_initial_heads_as_B11':True,'fixed_settings_and_90_epochs_verified':True,'training_pair_ids_groups_and_count_verified':True,'dev_pair_diagnostics_recomputed_from_rounded_csvs':True,'per_seed':details,'mean':float(scores.mean()),'sample_sd':float(scores.std(ddof=1))}
(out/'record_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
