"""B9 log-target/Huber training, shared unchanged by B10 except its penalty."""
from __future__ import annotations
import argparse
import copy
import csv
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.train_gated_residual import GatedResidual,gate_diagnostics
from B_nutrition_estimation.train_input_comparison import load_feature,sha256,standardize
from src.evaluate import TARGETS,evaluate,load_split,normalized_nutrient_mae,write_predictions


class GatedLogModel(GatedResidual):
    def __init__(self):
        super().__init__()
        self.output=self.output[0]  # Retain the existing Linear weights; remove only Softplus.


def fit_log_targets(train):
    if not np.isfinite(train).all() or (train<0).any():raise ValueError('Invalid training labels')
    u=np.log1p(train)
    return u.mean(0).astype(np.float32),(u.std(0)+1e-6).astype(np.float32)


def encode_targets(labels,mean,std):return (np.log1p(labels)-mean)/std


def physical_predictions(z,mean,std):return torch.expm1(z*std+mean).clamp(min=0)


def scaled_huber_loss(prediction,truth):
    return nn.functional.smooth_l1_loss(prediction,truth,beta=1.,reduction='mean')


def energy_consistency_loss(physical):
    macro=4*physical[:,2]+4*physical[:,3]+9*physical[:,4]
    return nn.functional.smooth_l1_loss(torch.log1p(physical[:,1]),torch.log1p(macro),beta=1.,reduction='mean')


def training_loss(condition,prediction,truth,mean,std):
    huber=scaled_huber_loss(prediction,truth)
    if condition=='B9':return huber,huber,huber.new_zeros(())
    if condition!='B10':raise ValueError('Expected B9 or B10')
    physical=physical_predictions(prediction,mean,std)
    if not torch.isfinite(physical).all():raise FloatingPointError('Non-finite inverse target transform')
    consistency=energy_consistency_loss(physical)
    return huber+.1*consistency,huber,consistency


def predict_physical(model,original,crop,mean,std):
    model.eval()
    with torch.inference_mode():values=physical_predictions(model(original,crop),mean,std).cpu().numpy()
    if not np.isfinite(values).all() or (values<0).any():raise FloatingPointError('Invalid physical predictions')
    return values


def physical_diagnostics(truth,prediction):
    error=np.abs(prediction-truth)
    gap=np.abs(prediction[:,1]-(4*prediction[:,2]+4*prediction[:,3]+9*prediction[:,4]))
    return {'tail_absolute_error':{t:{'median':float(np.percentile(error[:,i],50)),
               'p90':float(np.percentile(error[:,i],90)),'p95':float(np.percentile(error[:,i],95))}
               for i,t in enumerate(TARGETS)},
            'energy_consistency_gap_kcal':{'mean':float(gap.mean()),'median':float(np.median(gap))},
            'used_for_checkpoint_selection':False}


def main(condition='B9'):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--weight-decay',type=float,default=.001)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--threads',type=int,default=1);args=parser.parse_args()
    assert condition in ('B9','B10') and args.epochs>0 and args.threads>0
    torch.set_num_threads(args.threads)
    train_ids,_,y_train=load_split(ROOT/'data/splits/train.csv')
    dev_ids,groups,y_dev=load_split(ROOT/'data/splits/dev.csv');ids=train_ids+dev_ids;n_train=len(train_ids)
    original=load_feature(args.input_root/'clip_original.npz',ids,512)
    crop=load_feature(args.input_root/'clip_crop.npz',ids,512)
    ot,od,om,os=standardize(original[:n_train],original[n_train:])
    ct,cd,cm,cs=standardize(crop[:n_train],crop[n_train:])
    ot,ct,od,cd=map(torch.tensor,(ot,ct,od,cd))
    mean_np,std_np=fit_log_targets(y_train);mean,std=torch.tensor(mean_np),torch.tensor(std_np)
    labels=torch.tensor(encode_targets(y_train,mean_np,std_np),dtype=torch.float32)
    train_scale=y_train.mean(0).astype(np.float32)  # Reporting metric only, not the fitted target transform.
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    settings.update(condition=condition,huber_delta=1.,consistency_weight=.1 if condition=='B10' else 0.)
    out=args.output_root/condition;out.mkdir(parents=True,exist_ok=False);(out/'checkpoints').mkdir()
    logs=[];per_seed={};started_all=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed);model=GatedLogModel()
        assert sum(p.numel() for p in model.parameters())==74565
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        generator=torch.Generator().manual_seed(seed);best={'score':float('inf')};started=time.perf_counter()
        for epoch in range(1,args.epochs+1):
            epoch_started=time.perf_counter();model.train();sums=np.zeros(3)
            for index in torch.randperm(n_train,generator=generator).split(args.batch_size):
                optimizer.zero_grad();z=model(ot[index],ct[index])
                total,huber,consistency=training_loss(condition,z,labels[index],mean,std)
                if not torch.isfinite(total):raise FloatingPointError('Non-finite loss')
                total.backward();optimizer.step()
                sums+=np.array([total.item(),huber.item(),consistency.item()])*len(index)
            prediction=predict_physical(model,od,cd,mean,std)
            score=normalized_nutrient_mae(y_dev,prediction,train_scale)
            logs.append({'seed':seed,'epoch':epoch,'train_loss':round(sums[0]/n_train,6),
                'train_huber_loss':round(sums[1]/n_train,6),'train_consistency_loss':round(sums[2]/n_train,6),
                'epoch_seconds':round(time.perf_counter()-epoch_started,6),'dev_normalized_nutrient_mae':round(score,6)})
            with (out/'training_log.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(logs[0]));w.writeheader();w.writerows(logs)
            if score<best['score']:
                best={'score':score,'epoch':epoch,'state':copy.deepcopy(model.state_dict()),'prediction':prediction.copy()}
            print(f'{condition} seed {seed} epoch {epoch}/{args.epochs}: {score:.6f}',flush=True)
        checkpoint={'condition':condition,'state_dict':best['state'],'targets':TARGETS,'seed':seed,'best_epoch':best['epoch'],
            'settings':settings,'normalization':{'original_mean':torch.tensor(om),'original_std':torch.tensor(os),
              'crop_mean':torch.tensor(cm),'crop_std':torch.tensor(cs),'log_target_mean':mean,'log_target_std':std},
            'training_target_mean_for_metrics':torch.tensor(train_scale)}
        path=out/'checkpoints'/f'seed{seed}.pt';torch.save(checkpoint,path)
        saved=torch.load(path,map_location='cpu',weights_only=False)
        restored=GatedLogModel();restored.load_state_dict(saved['state_dict']);norm=saved['normalization']
        original_dev=(torch.tensor(original[n_train:])-norm['original_mean'])/norm['original_std']
        crop_dev=(torch.tensor(crop[n_train:])-norm['crop_mean'])/norm['crop_std']
        restored_prediction=predict_physical(restored,original_dev,crop_dev,norm['log_target_mean'],norm['log_target_std'])
        np.testing.assert_allclose(restored_prediction,best['prediction'],rtol=1e-5,atol=1e-4)
        write_predictions(out/f'dev_predictions_seed{seed}.csv',dev_ids,groups,y_dev,best['prediction'])
        per_seed[str(seed)]={'best_epoch':best['epoch'],'seconds':time.perf_counter()-started,'checkpoint_reload_verified':True,
            'dev':evaluate(y_dev,best['prediction'],groups,train_scale),
            'diagnostics':physical_diagnostics(y_dev,best['prediction']),
            'gate_diagnostics':gate_diagnostics(restored,od,cd)}
    scores=np.array([v['dev']['normalized_nutrient_mae'] for v in per_seed.values()])
    metrics={'status':'completed','condition':condition,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'settings':settings,'n_train':n_train,'n_dev':len(dev_ids),'target_order':TARGETS,'parameter_count':74565,
        'clip_encoder_instantiated':False,'clip_parameters_optimized':0,'normalization_fit':'train_only',
        'target_transform':{'name':'train-standardized log1p','mean':mean_np.tolist(),'std':std_np.tolist()},
        'initialization':'Fresh seed-matched B8 gated head; existing Linear retained, Softplus removed. No continuation from a trained B8/B9 checkpoint.',
        'inputs_sha256':{'original':sha256(args.input_root/'clip_original.npz'),'crop':sha256(args.input_root/'clip_crop.npz')},
        'split_sha256':{n:sha256(ROOT/f'data/splits/{n}.csv') for n in ('train','dev')},
        'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
                       'device':'cpu','precision':'float32','threads':torch.get_num_threads()},
        'per_seed':per_seed,'summary':{'normalized_nutrient_mae_mean':float(scores.mean()),
            'normalized_nutrient_mae_std':float(scores.std(ddof=1)) if len(scores)>1 else None,'seconds':time.perf_counter()-started_all}}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__=='__main__':main('B9')
