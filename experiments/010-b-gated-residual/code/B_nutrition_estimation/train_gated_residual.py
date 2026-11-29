"""Train B8 on frozen CLIP original/crop features using gated residual fusion."""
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

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.train_input_comparison import DualView, load_feature, predict, sha256, standardize
from src.evaluate import TARGETS,evaluate,load_split,normalized_nutrient_mae,write_predictions


class GatedResidual(DualView):
    """B4 projections/head plus the predeclared 64-dimensional residual gate."""
    def __init__(self):
        super().__init__(with_geometry=False)
        self.gate=nn.Linear(128,64)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias,-2.)

    def fusion(self,original,crop):
        h_original=self.original(original)
        h_crop=self.masked(crop)
        gate=torch.sigmoid(self.gate(torch.cat([h_original,h_crop],dim=1)))
        fused=torch.cat([h_original,h_original+gate*h_crop],dim=1)
        return fused,gate

    def forward(self,original,crop,geometry=None):
        fused,_=self.fusion(original,crop)
        return self.output(self.dropout(fused))


def gate_diagnostics(model,original,crop):
    model.eval()
    with torch.inference_mode():
        _,values=model.fusion(original,crop)
    a=values.cpu().numpy()
    return {'mean':float(a.mean()),'std':float(a.std()),
            'fraction_below_0_05':float((a<.05).mean()),
            'fraction_above_0_95':float((a>.95).mean()),
            'per_feature_mean':a.mean(0).tolist(),
            'per_feature_fraction_below_0_05':(a<.05).mean(0).tolist(),
            'per_feature_fraction_above_0_95':(a>.95).mean(0).tolist(),
            'used_for_checkpoint_selection':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--weight-decay',type=float,default=.001)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--threads',type=int,default=1)
    args=parser.parse_args()
    if args.epochs<1 or args.threads<1:parser.error('Positive epochs and threads required')
    torch.set_num_threads(args.threads)
    train_ids,_,y_train=load_split(ROOT/'data/splits/train.csv')
    dev_ids,dev_groups,y_dev=load_split(ROOT/'data/splits/dev.csv')
    ids=train_ids+dev_ids;n_train=len(train_ids)
    original=load_feature(args.input_root/'clip_original.npz',ids,512)
    crop=load_feature(args.input_root/'clip_crop.npz',ids,512)
    ot,od,om,os=standardize(original[:n_train],original[n_train:])
    ct,cd,cm,cs=standardize(crop[:n_train],crop[n_train:])
    train_tensors=(torch.tensor(ot),torch.tensor(ct))
    dev_tensors=(torch.tensor(od),torch.tensor(cd),None)
    target_scale_np=y_train.mean(0).astype(np.float32)
    assert (target_scale_np>0).all()
    target_scale=torch.tensor(target_scale_np)
    labels=torch.tensor(y_train/target_scale_np,dtype=torch.float32)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    out=args.output_root/'B8';out.mkdir(parents=True,exist_ok=False);(out/'checkpoints').mkdir()
    logs=[];per_seed={};started_all=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed)
        model=GatedResidual()
        assert sum(p.numel() for p in model.parameters())==74565
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        generator=torch.Generator().manual_seed(seed)
        best={'score':float('inf')};started=time.perf_counter()
        for epoch in range(1,args.epochs+1):
            epoch_started=time.perf_counter();model.train();loss_sum=0.
            for index in torch.randperm(n_train,generator=generator).split(args.batch_size):
                optimizer.zero_grad()
                output=model(train_tensors[0][index],train_tensors[1][index])
                loss=nn.functional.l1_loss(output,labels[index])
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
                loss.backward();optimizer.step();loss_sum+=loss.item()*len(index)
            prediction=predict(model,dev_tensors,target_scale)
            if not np.isfinite(prediction).all() or (prediction<0).any():
                raise FloatingPointError('Invalid development predictions')
            score=normalized_nutrient_mae(y_dev,prediction,target_scale_np)
            logs.append({'seed':seed,'epoch':epoch,'train_loss':round(loss_sum/n_train,6),
                         'epoch_seconds':round(time.perf_counter()-epoch_started,6),
                         'dev_normalized_nutrient_mae':round(score,6)})
            with (out/'training_log.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(logs[0]));writer.writeheader();writer.writerows(logs)
            if score<best['score']:
                best={'score':score,'epoch':epoch,'state':copy.deepcopy(model.state_dict()),
                      'prediction':prediction.copy()}
            print(f'B8 seed {seed} epoch {epoch}/{args.epochs}: {score:.6f}',flush=True)
        checkpoint={'condition':'B8','state_dict':best['state'],'target_scale':target_scale,
                    'targets':TARGETS,'normalization':{'original_mean':torch.tensor(om),
                    'original_std':torch.tensor(os),'crop_mean':torch.tensor(cm),'crop_std':torch.tensor(cs)},
                    'settings':settings,'seed':seed,'best_epoch':best['epoch']}
        path=out/'checkpoints'/f'seed{seed}.pt';torch.save(checkpoint,path)
        loaded=torch.load(path,map_location='cpu',weights_only=False)
        restored=GatedResidual();restored.load_state_dict(loaded['state_dict']);restored.eval()
        norm=loaded['normalization']
        original_dev=(torch.tensor(original[n_train:])-norm['original_mean'])/norm['original_std']
        crop_dev=(torch.tensor(crop[n_train:])-norm['crop_mean'])/norm['crop_std']
        restored_predictions=predict(restored,(original_dev,crop_dev,None),loaded['target_scale'])
        np.testing.assert_allclose(restored_predictions,best['prediction'],rtol=1e-5,atol=1e-4)
        write_predictions(out/f'dev_predictions_seed{seed}.csv',dev_ids,dev_groups,y_dev,best['prediction'])
        per_seed[str(seed)]={'best_epoch':best['epoch'],'seconds':time.perf_counter()-started,
                            'checkpoint_reload_verified':True,
                            'dev':evaluate(y_dev,best['prediction'],dev_groups,target_scale_np),
                            'gate_diagnostics':gate_diagnostics(restored,dev_tensors[0],dev_tensors[1])}
    scores=np.array([x['dev']['normalized_nutrient_mae'] for x in per_seed.values()])
    metrics={'status':'completed','condition':'B8',
             'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
             'settings':settings,'parameter_count':74565,'baseline_B4_parameter_count':66309,
             'gate_parameter_count':8256,'clip_parameters_optimized':0,
             'clip_encoder_instantiated':False,'n_train':n_train,'n_dev':len(dev_ids),
             'target_order':TARGETS,'normalization_fit':'train_only',
             'inputs_sha256':{'original':sha256(args.input_root/'clip_original.npz'),
                              'crop':sha256(args.input_root/'clip_crop.npz')},
             'split_sha256':{name:sha256(ROOT/f'data/splits/{name}.csv') for name in ('train','dev')},
             'environment':{'python':platform.python_version(),'torch':torch.__version__,
                            'numpy':np.__version__,'device':'cpu','threads':torch.get_num_threads(),
                            'precision':'float32','platform':platform.platform()},
             'per_seed':per_seed,'summary':{'normalized_nutrient_mae_mean':float(scores.mean()),
                         'normalized_nutrient_mae_std':float(scores.std(ddof=1)) if len(scores)>1 else None,
                         'seconds':time.perf_counter()-started_all}}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__=='__main__':main()
