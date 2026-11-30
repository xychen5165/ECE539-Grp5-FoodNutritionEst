"""Independently recompute complete B7 metrics and paired comparison evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--project',type=Path,required=True)
parser.add_argument('--run',type=Path,required=True)
parser.add_argument('--b6',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
sys.path.insert(0,str(args.project))
from src.evaluate import TARGETS,load_split,normalized_nutrient_mae,plate_bootstrap_ci
from B_nutrition_estimation.compare_input_conditions import paired_interval

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

run=args.run
results=run/'results/B7'
metrics=json.loads((results/'metrics.json').read_text())
environment=json.loads((run/'environment.json').read_text())
frozen=json.loads((run/'protocol-frozen.json').read_text())
status=json.loads((run/'status.json').read_text())
assert metrics['condition']=='B7' and metrics['status']=='completed'
assert status['stage']=='B7_finished' and status['stop_after_B7']
assert not status['B8_B10_started'] and not status['final_test_accessed']
assert metrics['code_commit']==environment['git_head']==frozen['code_commit']==status['git_head']
assert environment['git_status']==environment['git_remotes']==''
assert status['source_unchanged']
assert metrics['n_train']==2135 and metrics['n_dev']==538 and metrics['target_order']==TARGETS
assert metrics['parameter_counts']=={'head':66309,'selected_visual':87849216}
names=metrics['selected_visual_names']
for prefix in ('conv1.','ln_pre.','ln_post.')+tuple(f'transformer.resblocks.{i}.' for i in range(12)):
    assert any(n.startswith(prefix) for n in names),prefix
assert all(n in names for n in ('class_embedding','positional_embedding','proj'))
assert len(names)==len(set(names))
assert set(metrics['per_seed'])=={'0','1','2'}
for name,expected in environment['source_sha256'].items():
    assert digest(args.project/'B_nutrition_estimation'/name)==expected,name
for key,expected in {'epochs':30,'warmup_epochs':3,'head_lr':.001,'clip_lr':.000001,
                      'weight_decay':.001,'seeds':[0,1,2]}.items():
    assert metrics['settings'][key]==frozen[key]==expected,key
assert metrics['settings']['batch_size']==frozen['batch_size']
assert metrics['settings']['accumulation_steps']==frozen['accumulation_steps']
assert frozen['batch_size']*frozen['accumulation_steps']==32
memory=json.loads((run/f"memory-batch{frozen['batch_size']}.json").read_text())
assert memory['status']=='passed' and memory['development_labels_read'] is False
assert frozen['memory_decision_before_smoke_or_measured_dev_scores'] is True
assert digest(args.project/'experiments/009-b-full-visual-clip/protocol.json')==frozen['protocol_sha256']
_,_,train=load_split(args.project/'data/splits/train.csv')
ids,groups,truth=load_split(args.project/'data/splits/dev.csv')
assert len(ids)==538 and len(set(groups))==182
scale=train.mean(0)
with (results/'training_log.csv').open() as stream: logs=list(csv.DictReader(stream))
assert len(logs)==90
checks={};candidates={}
for seed in (0,1,2):
    series=[r for r in logs if int(r['seed'])==seed]
    assert [int(r['epoch']) for r in series]==list(range(1,31))
    assert all(r['phase']==('head_warmup' if int(r['epoch'])<=3 else 'full_visual') for r in series)
    assert np.isfinite([float(r['train_loss']) for r in series]).all()
    assert all(float(r['epoch_seconds'])>0 for r in series)
    with (results/f'dev_predictions_seed{seed}.csv').open() as stream: rows=list(csv.DictReader(stream))
    assert [r['dish_id'] for r in rows]==ids and [r['plate_group'] for r in rows]==groups
    labels=np.array([[float(r['true_'+t]) for t in TARGETS] for r in rows])
    pred=np.array([[float(r['pred_'+t]) for t in TARGETS] for r in rows])
    np.testing.assert_allclose(labels,truth,atol=.00051,rtol=0)
    assert pred.shape==(538,5) and np.isfinite(pred).all() and (pred>=0).all()
    candidates[seed]=pred
    score=normalized_nutrient_mae(truth,pred,scale)
    stored=metrics['per_seed'][str(seed)]
    assert abs(score-stored['dev']['normalized_nutrient_mae'])<.0001
    mae=np.abs(pred-truth).mean(0)
    np.testing.assert_allclose(mae,[stored['dev']['mae'][t] for t in TARGETS],atol=.002,rtol=0)
    interval=plate_bootstrap_ci(truth,pred,groups,scale)
    np.testing.assert_allclose(interval,stored['dev']['normalized_nutrient_mae_95ci'],atol=.0002,rtol=0)
    assert stored['dev']['n_plates']==182 and stored['checkpoint_reload_verified']
    assert all(stored['parameter_checks'].values())
    best=stored['best_epoch'];scores=[float(r['dev_normalized_nutrient_mae']) for r in series]
    assert 1<=best<=30 and scores[best-1]<=min(scores)+.000001
    checks[str(seed)]={'normalized_nutrient_mae_from_csv':score,'best_epoch':best,
                      'mae_from_csv':dict(zip(TARGETS,map(float,mae))),
                      'bootstrap_95ci_from_csv':list(interval),'prediction_rows':len(rows),
                      'parameter_and_reload_checks':True}
summary=np.array([metrics['per_seed'][str(s)]['dev']['normalized_nutrient_mae'] for s in (0,1,2)])
assert abs(float(summary.mean())-metrics['summary']['normalized_nutrient_mae_mean'])<1e-12
assert abs(float(summary.std(ddof=1))-metrics['summary']['normalized_nutrient_mae_std'])<1e-12
comparison=json.loads((run/'comparison.json').read_text())
gate=json.loads((run/'gate.json').read_text())
assert gate['status']=='passed' and gate['selected_baseline']=='B6' and gate['gate']['B6']['passed']
assert comparison['status']=='completed' and comparison['primary_comparison']=='B7_minus_B6'
assert comparison['n_dev']==538 and comparison['n_dev_groups']==182
assert comparison['bootstrap_draws']==1000 and comparison['bootstrap_seed']==0
assert comparison['final_test_accessed'] is False
paired=[]
for name,folder in [('B6',args.b6),('B4',args.project/'experiments/006-b-natural-crop/results/B4')]:
    for seed in (0,1,2):
        with (folder/f'dev_predictions_seed{seed}.csv').open() as stream: rows=list(csv.DictReader(stream))
        assert [r['dish_id'] for r in rows]==ids and [r['plate_group'] for r in rows]==groups
        baseline=np.array([[float(r['pred_'+t]) for t in TARGETS] for r in rows])
        candidate=candidates[seed]
        expected=comparison['comparisons']['B7_minus_'+name][str(seed)]
        delta=np.abs(candidate-truth).mean(0)-np.abs(baseline-truth).mean(0)
        np.testing.assert_allclose(delta,[expected['mae_delta'][t] for t in TARGETS],atol=1e-10,rtol=0)
        difference=normalized_nutrient_mae(truth,candidate,scale)-normalized_nutrient_mae(truth,baseline,scale)
        assert abs(difference-expected['normalized_nutrient_mae_delta'])<1e-10
        interval=paired_interval(truth,baseline,candidate,groups,scale)
        np.testing.assert_allclose(interval,expected['paired_plate_bootstrap_95ci'],atol=1e-10,rtol=0)
        paired.append({'comparison':'B7_minus_'+name,'seed':seed,'passed':True})
report={'status':'passed','execution_commit':metrics['code_commit'],'training_log_rows':90,
        'canonical_dev_dishes':538,'dev_plate_groups':182,'all_three_seeds_verified':True,
        'source_matches_clean_execution_snapshot':True,'final_test_accessed':False,
        'csv_rounding_tolerances':{'normalized_mae':.0001,'physical_mae':.002,'bootstrap_endpoints':.0002},
        'seeds':checks,'paired_comparisons_recomputed':paired}
args.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
