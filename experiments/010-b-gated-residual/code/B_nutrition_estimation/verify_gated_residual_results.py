"""Recompute B8 metrics and paired intervals from saved predictions and labels."""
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
    parser.add_argument('--run-root',type=Path,required=True);args=parser.parse_args()
    run=args.run_root;folder=run/'results/B8'
    m=json.loads((folder/'metrics.json').read_text());e=json.loads((run/'environment.json').read_text())
    c=json.loads((run/'comparison.json').read_text())
    assert m['status']=='completed' and m['condition']=='B8'
    assert m['code_commit']==e['git_head'] and e['git_status']==e['git_remotes']==''
    assert m['parameter_count']==74565 and m['gate_parameter_count']==8256
    assert m['baseline_B4_parameter_count']==66309 and m['clip_parameters_optimized']==0
    assert m['clip_encoder_instantiated'] is False and m['normalization_fit']=='train_only'
    assert m['n_train']==2135 and m['n_dev']==538 and m['target_order']==TARGETS
    assert set(m['per_seed'])=={'0','1','2'}
    for name,digest in e['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    for key,value in {'epochs':30,'batch_size':32,'lr':.001,'weight_decay':.001,'seeds':[0,1,2],'threads':1}.items():
        assert m['settings'][key]==value,key
    for name,digest in m['split_sha256'].items():
        assert hashlib.sha256((ROOT/f'data/splits/{name}.csv').read_bytes()).hexdigest()==digest
    _,_,train=load_split(ROOT/'data/splits/train.csv');scale=train.mean(0)
    ids,groups,truth=load_split(ROOT/'data/splits/dev.csv')
    assert len(ids)==538 and len(set(groups))==182
    with (folder/'training_log.csv').open() as f:logs=list(csv.DictReader(f))
    assert len(logs)==90
    report={}
    for seed in (0,1,2):
        series=[r for r in logs if int(r['seed'])==seed]
        assert [int(r['epoch']) for r in series]==list(range(1,31))
        assert np.isfinite([float(r['train_loss']) for r in series]).all()
        with (folder/f'dev_predictions_seed{seed}.csv').open() as f:rows=list(csv.DictReader(f))
        assert [r['dish_id'] for r in rows]==ids and [r['plate_group'] for r in rows]==groups
        labels=np.array([[float(r['true_'+t]) for t in TARGETS] for r in rows])
        prediction=np.array([[float(r['pred_'+t]) for t in TARGETS] for r in rows])
        np.testing.assert_allclose(labels,truth,rtol=0,atol=.00051)
        assert prediction.shape==(538,5) and np.isfinite(prediction).all() and (prediction>=0).all()
        stored=m['per_seed'][str(seed)];assert stored['checkpoint_reload_verified']
        assert stored['gate_diagnostics']['used_for_checkpoint_selection'] is False
        score=normalized_nutrient_mae(truth,prediction,scale)
        assert abs(score-stored['dev']['normalized_nutrient_mae'])<.0001
        np.testing.assert_allclose(np.abs(prediction-truth).mean(0),[stored['dev']['mae'][t] for t in TARGETS],rtol=0,atol=.002)
        np.testing.assert_allclose(plate_bootstrap_ci(truth,prediction,groups,scale),stored['dev']['normalized_nutrient_mae_95ci'],rtol=0,atol=.0002)
        best=stored['best_epoch'];scores=[float(r['dev_normalized_nutrient_mae']) for r in series]
        assert 1<=best<=30 and scores[best-1]<=min(scores)+.000001
        with (ROOT/f'experiments/006-b-natural-crop/results/B4/dev_predictions_seed{seed}.csv').open() as f:base_rows=list(csv.DictReader(f))
        assert [r['dish_id'] for r in base_rows]==ids and [r['plate_group'] for r in base_rows]==groups
        base=np.array([[float(r['pred_'+t]) for t in TARGETS] for r in base_rows])
        expected=c['comparisons']['B8_minus_B4'][str(seed)]
        delta=score-normalized_nutrient_mae(truth,base,scale)
        assert abs(delta-expected['normalized_nutrient_mae_delta'])<1e-10
        np.testing.assert_allclose(paired_interval(truth,base,prediction,groups,scale),expected['paired_plate_bootstrap_95ci'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(np.abs(prediction-truth).mean(0)-np.abs(base-truth).mean(0),[expected['mae_delta'][t] for t in TARGETS],rtol=0,atol=1e-10)
        report[str(seed)]={'normalized_nutrient_mae_from_csv':score,'best_epoch':best,'n_dev_predictions':538,'paired_B4_comparison_recomputed':True}
    values=np.array([m['per_seed'][str(s)]['dev']['normalized_nutrient_mae'] for s in (0,1,2)])
    assert abs(values.mean()-m['summary']['normalized_nutrient_mae_mean'])<1e-12
    assert abs(values.std(ddof=1)-m['summary']['normalized_nutrient_mae_std'])<1e-12
    output={'status':'passed','execution_commit':m['code_commit'],'all_three_seeds_verified':True,
            'training_log_rows':90,'n_dev':538,'n_dev_groups':182,'final_test_accessed':False,
            'csv_rounding_tolerances':{'normalized_mae':.0001,'physical_mae':.002,'bootstrap_endpoints':.0002},'per_seed':report}
    (run/'verification.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))


if __name__=='__main__':main()
