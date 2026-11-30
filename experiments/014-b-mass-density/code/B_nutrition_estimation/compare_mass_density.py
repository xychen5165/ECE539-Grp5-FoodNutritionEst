"""Verify canonical B12 predictions and compare with frozen B11/B6 records."""
import argparse,csv,json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.evaluate import TARGETS,load_split,normalized_nutrient_mae,plate_bootstrap_ci
from B_nutrition_estimation.compare_full_visual_clip import checked
from B_nutrition_estimation.compare_input_conditions import paired_interval

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);a=p.parse_args();run=a.run_root
    baseline_root=Path('/home/yuyf/cs539/b11-clip-vitb16-20261129')
    env=json.loads((run/'environment.json').read_text());m=json.loads((run/'results/B12/metrics.json').read_text())
    assert m['status']=='completed' and m['condition']=='B12' and m['code_commit']==env['git_head']
    assert m['n_train']==2135 and m['n_dev']==538 and set(m['per_seed'])=={'0','1','2'}
    assert m['parameter_counts']=={'head':66309,'selected_visual':14570496}
    for k,v in {'epochs':30,'warmup_epochs':3,'batch_size':8,'accumulation_steps':4,'head_lr':.001,'clip_lr':1e-5,'weight_decay':.001,'density_loss_weight':.25}.items():assert m['settings'][k]==v
    assert m['settings']['seeds']==[0,1,2]
    for rel,digest in env['source_sha256'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest
    _,_,train=load_split(ROOT/'data/splits/train.csv');ids,groups,y=load_split(ROOT/'data/splits/dev.csv');scale=train.mean(0)
    assert len(ids)==538 and len(set(groups))==182
    log=list(csv.DictReader((run/'results/B12/training_log.csv').open()));assert len(log)==90
    preds={};seed_checks={}
    for s in (0,1,2):
        part=[r for r in log if int(r['seed'])==s];assert [int(r['epoch']) for r in part]==list(range(1,31))
        assert all(r['phase']==('head_warmup' if int(r['epoch'])<=3 else 'partial_clip') for r in part)
        for r in part:
            assert abs(float(r['train_loss'])-float(r['train_total_loss'])-.25*float(r['train_density_loss']))<2e-6
        pred=checked(run/'results/B12',s,ids,groups,y);preds[s]=pred;stored=m['per_seed'][str(s)]
        assert stored['checkpoint_reload_verified'] and all(stored['parameter_checks'].values())
        score=normalized_nutrient_mae(y,pred,scale);assert abs(score-stored['dev']['normalized_nutrient_mae'])<1e-4
        mae=np.abs(pred-y).mean(0);np.testing.assert_allclose(mae,[stored['dev']['mae'][t] for t in TARGETS],atol=.002,rtol=0)
        ci=plate_bootstrap_ci(y,pred,groups,scale);np.testing.assert_allclose(ci,stored['dev']['normalized_nutrient_mae_95ci'],atol=.0002,rtol=0)
        best=stored['best_epoch'];scores=[float(r['dev_normalized_nutrient_mae']) for r in part];assert scores[best-1]<=min(scores)+1e-6
        density_rows=list(csv.DictReader((run/f'results/B12/dev_density_seed{s}.csv').open()));assert [r['dish_id'] for r in density_rows]==ids
        density_pred=np.array([[float(r['pred_per_g_'+t]) for t in TARGETS[1:]] for r in density_rows]);density_y=y[:,1:]/y[:,:1]
        np.testing.assert_allclose(density_pred,pred[:,1:]/pred[:,:1],atol=.003,rtol=.003)
        np.testing.assert_allclose(np.abs(density_pred-density_y).mean(0),[stored['dev_density_mae'][t] for t in TARGETS[1:]],atol=1e-5,rtol=1e-4)
        seed_checks[str(s)]={'score_from_csv':score,'mae_from_csv':dict(zip(TARGETS,map(float,mae))),'best_epoch':best,'reload_and_frozen_checks':True}
    comparisons={}
    for name,folder in [('B11',baseline_root/'run/results/B11'),('B6',Path('/home/yuyf/cs539/b6-run-20261122/results/B6'))]:
        rows={}
        for s in (0,1,2):
            b=checked(folder,s,ids,groups,y);c=preds[s]
            rows[str(s)]={'normalized_nutrient_mae_delta':normalized_nutrient_mae(y,c,scale)-normalized_nutrient_mae(y,b,scale),
                'mae_delta':dict(zip(TARGETS,map(float,np.abs(c-y).mean(0)-np.abs(b-y).mean(0)))),
                'paired_plate_bootstrap_95ci':paired_interval(y,b,c,groups,scale)}
        comparisons['B12_minus_'+name]=rows
    scores=np.array([m['per_seed'][str(s)]['dev']['normalized_nutrient_mae'] for s in (0,1,2)])
    np.testing.assert_allclose([scores.mean(),scores.std(ddof=1)],[m['summary']['normalized_nutrient_mae_mean'],m['summary']['normalized_nutrient_mae_std']],atol=1e-12,rtol=0)
    report={'status':'passed','primary_comparison':'B12_minus_B11','comparisons':comparisons,'seeds':seed_checks,'n_dev':538,'n_dev_groups':182,
        'bootstrap_draws':1000,'bootstrap_seed':0,'training_log_rows':90,'final_test_accessed':False,
        'interpretation':'Negative deltas favor B12. Treatment combines explicit mass-density factorization and fixed density auxiliary loss; no isolated attribution to either component.'}
    (run/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');(run/'verification.json').write_text(json.dumps({'status':'passed','all_three_seeds_recomputed':True,'checkpoint_reloads_verified':True,'all_sources_match_execution_snapshot':True,'test_accessed':False},indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
