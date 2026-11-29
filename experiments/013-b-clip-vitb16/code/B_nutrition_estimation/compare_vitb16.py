"""Compare the official B/16 encoder package with B6 and retained B4."""
from pathlib import Path
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.compare_full_visual_clip import checked
from B_nutrition_estimation.compare_input_conditions import paired_interval
from src.evaluate import TARGETS,load_split,normalized_nutrient_mae


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--b11-results',type=Path,required=True);p.add_argument('--b6-results',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    _,_,train=load_split(ROOT/'data/splits/train.csv');ids,groups,truth=load_split(ROOT/'data/splits/dev.csv');scale=train.mean(0)
    assert len(ids)==538 and len(set(groups))==182
    comparisons={}
    for name,folder in [('B6',a.b6_results),('B4',ROOT/'experiments/006-b-natural-crop/results/B4')]:
        records={}
        for seed in (0,1,2):
            baseline=checked(folder,seed,ids,groups,truth);candidate=checked(a.b11_results,seed,ids,groups,truth)
            delta=np.abs(candidate-truth).mean(0)-np.abs(baseline-truth).mean(0)
            records[str(seed)]={'mae_delta':dict(zip(TARGETS,map(float,delta))),
                'normalized_nutrient_mae_delta':normalized_nutrient_mae(truth,candidate,scale)-normalized_nutrient_mae(truth,baseline,scale),
                'paired_plate_bootstrap_95ci':paired_interval(truth,baseline,candidate,groups,scale)}
        comparisons['B11_minus_'+name]=records
    report={'status':'completed','primary_comparison':'B11_minus_B6','comparisons':comparisons,'n_dev':538,'n_dev_groups':182,
       'bootstrap_draws':1000,'bootstrap_seed':0,'final_test_accessed':False,
       'interpretation':'Negative deltas favor B11. This compares pretrained encoder packages, not patch size in isolation.',
       'limitations':'B/16 features newly encoded FP32 on this server; B/32 feature cache was historical Colab. Inputs, B6 training runtime/recipe and reconstructed head initialization otherwise match.'}
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
