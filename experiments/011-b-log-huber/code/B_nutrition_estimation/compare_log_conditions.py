"""Paired B9-B8/B4 or B10-B9/B4 comparisons, including energy-gap diagnostics."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.compare_full_visual_clip import checked
from B_nutrition_estimation.compare_input_conditions import paired_interval
from src.evaluate import TARGETS,load_split,normalized_nutrient_mae


def gap(values):
    d=np.abs(values[:,1]-(4*values[:,2]+4*values[:,3]+9*values[:,4]))
    return {'mean':float(d.mean()),'median':float(np.median(d))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('condition',choices=['B9','B10'])
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    primary='B8' if args.condition=='B9' else 'B9'
    base_metrics=json.loads((args.baseline/'metrics.json').read_text())
    assert base_metrics['condition']==primary and base_metrics['status']=='completed'
    assert set(base_metrics['per_seed'])=={'0','1','2'}
    _,_,train=load_split(ROOT/'data/splits/train.csv');scale=train.mean(0)
    ids,groups,truth=load_split(ROOT/'data/splits/dev.csv')
    comparisons={}
    for name,folder in [(primary,args.baseline),('B4',ROOT/'experiments/006-b-natural-crop/results/B4')]:
        records={}
        for seed in (0,1,2):
            base=checked(folder,seed,ids,groups,truth);candidate=checked(args.candidate,seed,ids,groups,truth)
            delta=np.abs(candidate-truth).mean(0)-np.abs(base-truth).mean(0)
            bg,cg=gap(base),gap(candidate)
            records[str(seed)]={'mae_delta':dict(zip(TARGETS,map(float,delta))),
                'normalized_nutrient_mae_delta':normalized_nutrient_mae(truth,candidate,scale)-normalized_nutrient_mae(truth,base,scale),
                'paired_plate_bootstrap_95ci':paired_interval(truth,base,candidate,groups,scale),
                'energy_consistency_gap_kcal':{'baseline':bg,'candidate':cg,'delta':{k:cg[k]-bg[k] for k in bg}}}
        comparisons[args.condition+'_minus_'+name]=records
    output={'status':'completed','condition':args.condition,'primary_comparison':args.condition+'_minus_'+primary,
        'n_dev':len(ids),'n_dev_groups':len(set(groups)),'bootstrap_draws':1000,'bootstrap_seed':0,
        'comparisons':comparisons,'final_test_accessed':False,
        'interpretation':'Negative predictive MAE deltas favor the candidate. A smaller consistency gap alone is not predictive improvement.',
        'runtime_limit':'Primary adjacent comparisons use the same server runtime; historical B4 was Colab.'}
    args.output.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))


if __name__=='__main__':main()
