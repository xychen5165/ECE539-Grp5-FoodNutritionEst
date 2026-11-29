"""CPU-only verification of B11/B12, ensemble and retained diagnostics."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np

def read(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--repo-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    w=a.workspace.resolve();repo=a.repo_root.resolve();sys.path.insert(0,str(w))
    from src.evaluate import TARGETS,load_split,normalized_nutrient_mae,plate_bootstrap_ci
    from B_nutrition_estimation.compare_input_conditions import paired_interval
    review=w/'artifacts/record-review';_,_,train=load_split(w/'data/splits/train.csv');ids,groups,y=load_split(w/'data/splits/dev.csv');scale=train.mean(0)
    assert len(train)==2135 and len(ids)==538 and len(set(groups))==182 and not (w/'data/splits/test.csv').exists()
    pred={};checks={}
    def prediction(folder,s):
        rows=read(folder/f'dev_predictions_seed{s}.csv');assert [r['dish_id'] for r in rows]==ids and [r['plate_group'] for r in rows]==groups
        truth=np.array([[float(r['true_'+t]) for t in TARGETS] for r in rows]);np.testing.assert_allclose(truth,y,atol=.00051,rtol=0)
        values=np.array([[float(r['pred_'+t]) for t in TARGETS] for r in rows]);assert np.isfinite(values).all() and (values>=0).all();return values
    for condition,dirname in [('B11','013-b-clip-vitb16'),('B12','014-b-mass-density')]:
        run=review/condition;env=json.loads((run/'environment.json').read_text());m=json.loads((run/f'results/{condition}/metrics.json').read_text())
        assert m['condition']==condition and m['status']=='completed' and m['code_commit']==env['git_head'];assert m['n_train']==2135 and m['n_dev']==538
        for rel,digest in env['source_sha256'].items():assert sha(w/(rel if '/' in rel else 'B_nutrition_estimation/'+rel))==digest
        for rel,digest in env.get('tests_sha256',{}).items():assert sha(w/rel)==digest
        if 'evaluation_sha256' in env:assert sha(w/'src/evaluate.py')==env['evaluation_sha256']
        assert m['model']=='ViT-B-16' and m['parameter_counts']=={'head':66309,'selected_visual':14570496}
        for k,v in {'epochs':30,'warmup_epochs':3,'batch_size':8,'accumulation_steps':4,'head_lr':.001,'clip_lr':1e-5,'weight_decay':.001}.items():assert m['settings'][k]==v
        assert m['settings']['seeds']==[0,1,2]
        if condition=='B12':assert m['settings']['density_loss_weight']==.25
        logs=read(run/f'results/{condition}/training_log.csv');assert len(logs)==90;pred[condition]={};seedchecks={}
        for s in (0,1,2):
            part=[r for r in logs if int(r['seed'])==s];assert [int(r['epoch']) for r in part]==list(range(1,31));assert all(r['phase']==('head_warmup' if int(r['epoch'])<=3 else 'partial_clip') for r in part)
            values=prediction(run/f'results/{condition}',s);pred[condition][s]=values;stored=m['per_seed'][str(s)];score=normalized_nutrient_mae(y,values,scale)
            assert abs(score-stored['dev']['normalized_nutrient_mae'])<1e-4
            np.testing.assert_allclose(np.abs(values-y).mean(0),[stored['dev']['mae'][t] for t in TARGETS],atol=.002,rtol=0)
            np.testing.assert_allclose(plate_bootstrap_ci(y,values,groups,scale),stored['dev']['normalized_nutrient_mae_95ci'],atol=.0002,rtol=0)
            assert stored['checkpoint_reload_verified'] and all(stored['parameter_checks'].values())
            best=stored['best_epoch'];series=[float(r['dev_normalized_nutrient_mae']) for r in part];assert series[best-1]<=min(series)+1e-6
            if condition=='B12':
                assert all(abs(float(r['train_loss'])-float(r['train_total_loss'])-.25*float(r['train_density_loss']))<2e-6 for r in part)
                density=read(run/f'results/B12/dev_density_seed{s}.csv');assert [r['dish_id'] for r in density]==ids
                dt=np.array([[float(r['true_per_g_'+t]) for t in TARGETS[1:]] for r in density]);dp=np.array([[float(r['pred_per_g_'+t]) for t in TARGETS[1:]] for r in density])
                np.testing.assert_allclose(dt,y[:,1:]/y[:,:1],rtol=0,atol=1e-12);np.testing.assert_allclose(dp,values[:,1:]/values[:,:1],atol=.003,rtol=.003)
                np.testing.assert_allclose(np.abs(dp-dt).mean(0),[stored['dev_density_mae'][t] for t in TARGETS[1:]],atol=1e-5,rtol=1e-4)
            seedchecks[str(s)]={'score_from_csv':score,'best_epoch':best,'checkpoint_and_parameter_evidence':True}
        scores=np.array([m['per_seed'][str(s)]['dev']['normalized_nutrient_mae'] for s in (0,1,2)])
        np.testing.assert_allclose([scores.mean(),scores.std(ddof=1)],[m['summary']['normalized_nutrient_mae_mean'],m['summary']['normalized_nutrient_mae_std']],atol=1e-12,rtol=0)
        comp=json.loads((run/'comparison.json').read_text());paired=0
        for label,records in comp['comparisons'].items():
            baseline=label.split('_minus_')[1]
            folder={'B4':w/'experiments/006-b-natural-crop/results/B4','B6':review/'B6/results/B6','B11':review/'B11/results/B11'}[baseline]
            for s in (0,1,2):
                old=prediction(folder,s);new=pred[condition][s];r=records[str(s)]
                delta=normalized_nutrient_mae(y,new,scale)-normalized_nutrient_mae(y,old,scale);assert abs(delta-r['normalized_nutrient_mae_delta'])<1e-10
                np.testing.assert_allclose(np.abs(new-y).mean(0)-np.abs(old-y).mean(0),[r['mae_delta'][t] for t in TARGETS],atol=1e-10,rtol=0)
                np.testing.assert_allclose(paired_interval(y,old,new,groups,scale),r['paired_plate_bootstrap_95ci'],atol=1e-10,rtol=0);paired+=1
        checks[condition]={'seeds':seedchecks,'paired_comparisons_recomputed':paired,'training_log_rows':90,'status':'passed'}
    ensemble=review/'B11/results/ensemble';em=json.loads((ensemble/'metrics.json').read_text());erows=read(ensemble/'dev_predictions_mean.csv')
    assert [r['dish_id'] for r in erows]==ids and [r['plate_group'] for r in erows]==groups
    ep=np.array([[float(r['pred_'+t]) for t in TARGETS] for r in erows]);mean=np.mean([pred['B11'][s] for s in (0,1,2)],0)
    np.testing.assert_allclose(ep,mean,atol=1e-12,rtol=0);es=normalized_nutrient_mae(y,ep,scale);assert abs(es-em['dev']['normalized_nutrient_mae_full_precision'])<1e-12
    diagnostic=review/'diagnostics';analysis=json.loads((diagnostic/'error-analysis/analysis.json').read_text());table=read(diagnostic/'error-analysis/per_dish_errors.csv')
    assert [r['dish_id'] for r in table]==ids
    allpred=np.stack([pred['B11'][s] for s in (0,1,2)]);errors=np.mean(np.abs(allpred-y)[:,:,1:]/scale[1:],axis=(0,2))
    np.testing.assert_allclose(errors,[float(r['B11_normalized_error_mean_across_seeds']) for r in table],atol=1e-12,rtol=0)
    assert abs(errors.mean()-analysis['B11_raw_score_mean_across_seeds'])<1e-12
    for r in analysis['error_concentration']:assert abs(np.sort(errors)[::-1][:r['n_dishes']].sum()/errors.sum()-r['share_total_error'])<1e-12
    oracle=allpred.copy();oracle[:,:,1:]*=(y[None,:,0]/allpred[:,:,0])[:,:,None]
    expected=np.mean([normalized_nutrient_mae(y,z,scale) for z in oracle]);assert abs(expected-analysis['mass_diagnostic']['oracle_mass_rescaled_score_mean'])<1e-12
    ann=read(diagnostic/'error-analysis/annotated_dev_segmentation_join.csv');whitelist=read(w/'artifacts/record-review/diagnostic-manifests/dev_tuning.csv')
    assert len(ann)==len(whitelist)==103 and {r['dish_id'] for r in ann}=={r['dish_id'] for r in whitelist}
    assert all(r['dish_id'] in ids and float(r['crop_bbox_ground_truth_food_coverage'])==1 for r in ann)
    assert sum(r['predicted_mask_matches_handoff']=='True' for r in ann)==45
    # Ground-truth/predicted pixels remain external: this validates retained joins,
    # not a new IoU calculation without the source masks.
    dr=json.loads((diagnostic/'neighbor/results.json').read_text());dp=read(diagnostic/'neighbor/predictions.csv');assert len(dp)==27
    i=ids.index(dr['dish_id']);assert all(v['passed'] and v['n_dev_reproduced']==538 for v in dr['native_baseline_reload_checks'].values())
    for r in dp:
        values=np.array([float(r['pred_'+t]) for t in TARGETS]);score=normalized_nutrient_mae(y[i:i+1],values[None,:],scale);assert abs(score-float(r['normalized_nutrient_error']))<1e-12
        np.testing.assert_allclose([float(r['true_'+t]) for t in TARGETS],y[i],atol=1e-12,rtol=0)
        if r['variant']=='baseline':np.testing.assert_allclose(values,pred['B11'][int(r['seed'])][i],atol=.001,rtol=1e-5)
    for row in dr['mean_across_seeds']:
        rr=[r for r in dp if r['fill']==row['fill'] and r['variant']==row['variant']];assert len(rr)==3
        for k,v in row.items():
            if k not in ['fill','variant','seeds']:assert abs(float(np.mean([float(r[k]) for r in rr]))-v)<1e-10
    manifests=0
    for dirname in ['013-b-clip-vitb16','014-b-mass-density','015-b-dev-error-analysis']:
        root=repo/'experiments'/dirname;spec=json.loads((root/'record-manifest.json').read_text())
        for rel,digest in spec['files'].items():assert sha(root/rel)==digest
        manifests+=1
    result={'status':'passed','conditions':checks,'B11_ensemble_score':es,'ensemble_prediction_rows':538,'diagnostics_recomputed':True,'annotation_joins_checked':103,
        'annotation_pixel_metrics_newly_recomputed':False,'neighbor_prediction_rows':27,'record_manifests_verified':manifests,
        'training_started':False,'weights_loaded':False,'test_accessed':False,'network_accessed':False}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
