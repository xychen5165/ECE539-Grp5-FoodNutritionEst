"""Independently recompute saved B9/B10 scores, tails and paired intervals."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.evaluate import TARGETS,load_split,normalized_nutrient_mae,plate_bootstrap_ci
from B_nutrition_estimation.compare_input_conditions import paired_interval


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('condition',choices=['B9','B10'])
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True);args=parser.parse_args()
    run=args.run_root;folder=run/'results'/args.condition
    m=json.loads((folder/'metrics.json').read_text());env=json.loads((run/'environment.json').read_text())
    comparison=json.loads((run/'comparison.json').read_text());primary='B8' if args.condition=='B9' else 'B9'
    assert m['status']=='completed' and m['condition']==args.condition
    assert m['code_commit']==env['git_head'] and env['git_status']==env['git_remotes']==''
    assert m['parameter_count']==74565 and m['clip_parameters_optimized']==0 and m['clip_encoder_instantiated'] is False
    assert m['normalization_fit']=='train_only' and m['n_train']==2135 and m['n_dev']==538 and m['target_order']==TARGETS
    assert set(m['per_seed'])=={'0','1','2'}
    for name,digest in env['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    expected_weight=0. if args.condition=='B9' else .1
    for key,value in {'epochs':30,'batch_size':32,'lr':.001,'weight_decay':.001,'seeds':[0,1,2],
                       'threads':1,'huber_delta':1.,'consistency_weight':expected_weight}.items():assert m['settings'][key]==value,key
    _,_,train=load_split(ROOT/'data/splits/train.csv');ids,groups,truth=load_split(ROOT/'data/splits/dev.csv');scale=train.mean(0)
    assert len(ids)==538 and len(set(groups))==182
    np.testing.assert_allclose(m['target_transform']['mean'],np.log1p(train).mean(0).astype(np.float32),rtol=0,atol=1e-7)
    np.testing.assert_allclose(m['target_transform']['std'],(np.log1p(train).std(0)+1e-6).astype(np.float32),rtol=0,atol=1e-7)
    with (folder/'training_log.csv').open() as f:logs=list(csv.DictReader(f))
    assert len(logs)==90
    predictions={};checks={}
    for seed in (0,1,2):
        series=[r for r in logs if int(r['seed'])==seed]
        assert [int(r['epoch']) for r in series]==list(range(1,31))
        for r in series:
            total,huber,penalty=[float(r[k]) for k in ('train_loss','train_huber_loss','train_consistency_loss')]
            assert np.isfinite([total,huber,penalty]).all() and min(total,huber,penalty)>=0
            assert abs(total-huber-expected_weight*penalty)<.000002
        with (folder/f'dev_predictions_seed{seed}.csv').open() as f:rows=list(csv.DictReader(f))
        assert [r['dish_id'] for r in rows]==ids and [r['plate_group'] for r in rows]==groups
        labels=np.array([[float(r['true_'+t]) for t in TARGETS] for r in rows])
        pred=np.array([[float(r['pred_'+t]) for t in TARGETS] for r in rows]);predictions[seed]=pred
        np.testing.assert_allclose(labels,truth,rtol=0,atol=.00051)
        assert pred.shape==(538,5) and np.isfinite(pred).all() and (pred>=0).all()
        stored=m['per_seed'][str(seed)];assert stored['checkpoint_reload_verified']
        score=normalized_nutrient_mae(truth,pred,scale)
        assert abs(score-stored['dev']['normalized_nutrient_mae'])<.0001
        np.testing.assert_allclose(np.abs(pred-truth).mean(0),[stored['dev']['mae'][t] for t in TARGETS],rtol=0,atol=.002)
        np.testing.assert_allclose(plate_bootstrap_ci(truth,pred,groups,scale),stored['dev']['normalized_nutrient_mae_95ci'],rtol=0,atol=.0002)
        diagnostics=stored['diagnostics'];assert diagnostics['used_for_checkpoint_selection'] is False
        for i,target in enumerate(TARGETS):
            for name,q in [('median',50),('p90',90),('p95',95)]:
                assert abs(float(np.percentile(np.abs(pred-truth)[:,i],q))-diagnostics['tail_absolute_error'][target][name])<.002
        gap=np.abs(pred[:,1]-(4*pred[:,2]+4*pred[:,3]+9*pred[:,4]))
        for name,value in [('mean',gap.mean()),('median',np.median(gap))]:
            assert abs(value-diagnostics['energy_consistency_gap_kcal'][name])<.011
        best=stored['best_epoch'];scores=[float(r['dev_normalized_nutrient_mae']) for r in series]
        assert 1<=best<=30 and scores[best-1]<=min(scores)+.000001
        checks[str(seed)]={'normalized_nutrient_mae_from_csv':score,'best_epoch':best,'prediction_rows':538,
                          'tails_and_energy_gap_recomputed':True,'checkpoint_reload_verified':True}
    assert comparison['primary_comparison']==args.condition+'_minus_'+primary
    paired=[]
    for name,basefolder in [(primary,args.baseline),('B4',ROOT/'experiments/006-b-natural-crop/results/B4')]:
        for seed in (0,1,2):
            with (basefolder/f'dev_predictions_seed{seed}.csv').open() as f:rows=list(csv.DictReader(f))
            assert [r['dish_id'] for r in rows]==ids and [r['plate_group'] for r in rows]==groups
            base=np.array([[float(r['pred_'+t]) for t in TARGETS] for r in rows]);pred=predictions[seed]
            stored=comparison['comparisons'][args.condition+'_minus_'+name][str(seed)]
            delta=normalized_nutrient_mae(truth,pred,scale)-normalized_nutrient_mae(truth,base,scale)
            assert abs(delta-stored['normalized_nutrient_mae_delta'])<1e-10
            np.testing.assert_allclose(np.abs(pred-truth).mean(0)-np.abs(base-truth).mean(0),[stored['mae_delta'][t] for t in TARGETS],rtol=0,atol=1e-10)
            np.testing.assert_allclose(paired_interval(truth,base,pred,groups,scale),stored['paired_plate_bootstrap_95ci'],rtol=0,atol=1e-10)
            for label,values in [('baseline',base),('candidate',pred)]:
                gap=np.abs(values[:,1]-(4*values[:,2]+4*values[:,3]+9*values[:,4]))
                for k,value in [('mean',gap.mean()),('median',np.median(gap))]:
                    assert abs(value-stored['energy_consistency_gap_kcal'][label][k])<1e-10
            paired.append({'comparison':args.condition+'_minus_'+name,'seed':seed,'passed':True})
    values=np.array([m['per_seed'][str(s)]['dev']['normalized_nutrient_mae'] for s in (0,1,2)])
    assert abs(values.mean()-m['summary']['normalized_nutrient_mae_mean'])<1e-12
    assert abs(values.std(ddof=1)-m['summary']['normalized_nutrient_mae_std'])<1e-12
    report={'status':'passed','condition':args.condition,'execution_commit':m['code_commit'],'training_log_rows':90,
            'n_dev':538,'n_dev_groups':182,'per_seed':checks,'paired_comparisons_recomputed':paired,
            'csv_tolerances':{'normalized_mae':.0001,'mae_and_tails':.002,'bootstrap':.0002,'energy_gap_kcal':.011},
            'train_log_statistics_recomputed':True,'final_test_accessed':False}
    (run/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
