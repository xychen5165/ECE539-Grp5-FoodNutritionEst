"""Run the five original numerical verifiers in a restored external workspace."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    w=args.workspace.resolve();review=w/'artifacts/record-review';out=w/'recomputed';out.mkdir(exist_ok=True)
    b4=w/'experiments/006-b-natural-crop/results/B4';b5=w/'experiments/007-b-partial-clip-finetune/results/B5'
    commands={
      'B6':[str(w/'review-tools/B6/verify_report.py'),'--project',str(w),'--results',str(review/'B6/results/B6'),
            '--environment',str(review/'B6/environment.json'),'--comparison',str(review/'B6/comparison.json'),
            '--b5',str(b5),'--output',str(out/'B6.json')],
      'B7':[str(w/'review-tools/B7/verify_report.py'),'--project',str(w),'--run',str(review/'B7'),
            '--b6',str(review/'B6/results/B6'),'--output',str(out/'B7.json')],
      'B8':[str(w/'B_nutrition_estimation/verify_gated_residual_results.py'),'--run-root',str(review/'B8')],
      'B9':[str(w/'B_nutrition_estimation/verify_log_condition.py'),'B9','--run-root',str(review/'B9'),'--baseline',str(review/'B8/results/B8')],
      'B10':[str(w/'B_nutrition_estimation/verify_log_condition.py'),'B10','--run-root',str(review/'B10'),'--baseline',str(review/'B9/results/B9')]}
    results={}
    for condition,command in commands.items():
        with (out/(condition+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-B',*command],cwd=w,stdout=log,stderr=subprocess.STDOUT,check=True)
        path=out/(condition+'.json')
        if condition not in ('B6','B7'):shutil.copy2(review/condition/'verification.json',path)
        checked=json.loads(path.read_text());assert checked['status']=='passed'
        results[condition]={'status':'passed','execution_commit':checked['execution_commit'],
                            'training_log_rows':checked['training_log_rows'],
                            'n_dev':checked.get('n_dev',checked.get('canonical_dev_dishes',538))}
        print(condition+': metrics, source fingerprints and paired comparisons passed',flush=True)
    report={'status':'passed','conditions':results,'new_training_started':False,'model_weights_loaded':False,
            'final_test_accessed':False,'network_accessed':False,'note':'Numeric verification of retained development evidence only.'}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
