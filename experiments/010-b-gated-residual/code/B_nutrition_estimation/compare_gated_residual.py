"""B8 versus retained B4, with ID/group/label-aligned paired uncertainty."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.compare_full_visual_clip import checked
from B_nutrition_estimation.compare_input_conditions import paired_interval
from src.evaluate import TARGETS,load_split,normalized_nutrient_mae


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b8-results',type=Path,required=True)
    parser.add_argument('--b4-results',type=Path,default=ROOT/'experiments/006-b-natural-crop/results/B4')
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    _,_,train=load_split(ROOT/'data/splits/train.csv')
    ids,groups,truth=load_split(ROOT/'data/splits/dev.csv');scale=train.mean(0)
    assert len(ids)==538 and len(set(groups))==182
    records={}
    for seed in (0,1,2):
        base=checked(args.b4_results,seed,ids,groups,truth)
        candidate=checked(args.b8_results,seed,ids,groups,truth)
        delta=np.abs(candidate-truth).mean(0)-np.abs(base-truth).mean(0)
        records[str(seed)]={'mae_delta':dict(zip(TARGETS,map(float,delta))),
                           'normalized_nutrient_mae_delta':normalized_nutrient_mae(truth,candidate,scale)-normalized_nutrient_mae(truth,base,scale),
                           'paired_plate_bootstrap_95ci':paired_interval(truth,base,candidate,groups,scale)}
    output={'status':'completed','primary_comparison':'B8_minus_B4',
            'comparisons':{'B8_minus_B4':records},'n_dev':538,'n_dev_groups':182,
            'bootstrap_draws':1000,'bootstrap_seed':0,'final_test_accessed':False,
            'interpretation':'Negative candidate-minus-baseline deltas favor B8',
            'runtime_limitation':'Historical B4 used Colab; B8 uses server CPU/PyTorch recorded in environment.json.'}
    args.output.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))


if __name__=='__main__':main()
