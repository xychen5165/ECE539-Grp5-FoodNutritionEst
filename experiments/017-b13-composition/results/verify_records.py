import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

repo = Path(sys.argv[1])
out = repo / 'experiments/017-b13-composition/results'
run = out / 'B13'
d = json.loads((run/'metrics.json').read_text())
assert d['status'] == 'completed'
assert (d['n_train'], d['n_dev'], d['n_ingredients']) == (2135, 538, 191)
assert set(d['per_seed']) == {'0','1','2'}
assert d['script_sha256'] == '905adbd3927ee4e2fe752dfd356d573147e418f11b2cd22cacc173d8072b8f10'
assert d['code_commit'] == '94249505a0853cef0494b183ef976c11ec246384'
assert d['parameter_counts'] == {'head': 90432, 'selected_visual': 14570496}
assert d['model'] == 'ViT-B-16'
for k,v in dict(epochs=30,warmup_epochs=3,batch_size=8,accumulation_steps=4,head_lr=.001,clip_lr=.00001,weight_decay=.001,workers=2,ingredient_weight=.1,seeds=[0,1,2]).items():
    assert d['settings'][k] == v, (k,d['settings'][k],v)
targets = d['target_order']
means = np.array([d['train_mean'][t] for t in targets])
baseline = repo / 'experiments/013-b-clip-vitb16/results/B11'
b = json.loads((baseline/'metrics.json').read_text())
assert all(d['inputs_sha256'][k] == b['inputs_sha256'][k] for k in ['original','crop'])
logs = list(csv.DictReader((run/'training_log.csv').open()))
assert len(logs) == 90
details = {}
for seed, entry in d['per_seed'].items():
    assert entry['checkpoint_reload_verified'] is True
    assert all(v is True for v in entry['parameter_checks'].values())
    rows = list(csv.DictReader((run/f'dev_predictions_seed{seed}.csv').open()))
    ref = list(csv.DictReader((baseline/f'dev_predictions_seed{seed}.csv').open()))
    assert len(rows) == len(ref) == 538
    assert [(r['dish_id'],r['plate_group']) for r in rows] == [(r['dish_id'],r['plate_group']) for r in ref]
    assert len({r['dish_id'] for r in rows}) == 538
    assert len({r['plate_group'] for r in rows}) == 182
    truth = np.array([[float(r[f'true_{t}']) for t in targets] for r in rows])
    ref_truth = np.array([[float(r[f'true_{t}']) for t in targets] for r in ref])
    np.testing.assert_array_equal(truth, ref_truth)
    pred = np.array([[float(r[f'pred_{t}']) for t in targets] for r in rows])
    assert np.isfinite(pred).all() and (pred >= 0).all()
    score = float((np.abs(pred-truth)/means)[:,1:].mean())
    assert abs(score - entry['dev']['normalized_nutrient_mae']) < .000051
    ingredient_rows = list(csv.DictReader((run/f'dev_ingredients_seed{seed}.csv').open()))
    assert [r['dish_id'] for r in ingredient_rows] == [r['dish_id'] for r in rows]
    sl = [r for r in logs if r['seed'] == seed]
    assert [int(r['epoch']) for r in sl] == list(range(1,31))
    assert [r['phase'] for r in sl] == ['head_warmup']*3 + ['partial_clip']*27
    best = next(r for r in sl if int(r['epoch']) == entry['best_epoch'])
    assert float(best['dev_normalized_nutrient_mae']) <= min(float(r['dev_normalized_nutrient_mae']) for r in sl) + .000001
    details[seed] = {'recomputed_normalized_nutrient_mae':score,'reported_normalized_nutrient_mae':entry['dev']['normalized_nutrient_mae'],'best_epoch':entry['best_epoch']}
scores = np.array([v['dev']['normalized_nutrient_mae'] for v in d['per_seed'].values()])
assert abs(scores.mean()-d['summary']['normalized_nutrient_mae_mean']) < 1e-12
assert abs(scores.std(ddof=1)-d['summary']['normalized_nutrient_mae_std']) < 1e-12
assert len(list(csv.DictReader((run/'ingredient_table.csv').open()))) == 191
smoke=json.loads((out/'smoke_metrics.json').read_text())
assert smoke['status']=='completed' and set(smoke['per_seed'])=={'0'}
assert smoke['per_seed']['0']['checkpoint_reload_verified'] is True
assert all(v is True for v in smoke['per_seed']['0']['parameter_checks'].values())
server_check=json.loads((out/'server_validation.json').read_text())
assert server_check['status']=='passed' and server_check['protected_files_unchanged']==532
result={'status':'passed','same_dev_dishes_and_groups_and_labels_as_B11':True,'same_feature_arrays_as_B11':True,'three_seeds_and_90_epochs_verified':True,'protocol_settings_verified':True,'per_seed':details,'mean':float(scores.mean()),'sample_sd':float(scores.std(ddof=1))}
(out/'record_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
