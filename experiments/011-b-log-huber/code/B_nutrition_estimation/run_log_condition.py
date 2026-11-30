"""Server-local B9/B10 condition: smoke, three seeds and paired verification."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.verify_b6_inputs import sha,EXPECTED_SPLITS,EXPECTED_FEATURES
from src.evaluate import load_split


def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('condition',choices=['B9','B10'])
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--run-root',type=Path,required=True);args=parser.parse_args()
    condition=args.condition;primary='B8' if condition=='B9' else 'B9'
    protocol_folder='011-b-log-huber' if condition=='B9' else '012-b-energy-consistency'
    if args.run_root.exists() or git('status','--porcelain') or git('remote'):
        parser.error('Need a fresh run root and a clean server-local source with no remotes')
    run=args.run_root;run.mkdir(parents=True);(run/'logs').mkdir();commit=git('rev-parse','HEAD')
    status={'condition':condition,'stage':'preflight','git_head':commit,'start_unix':time.time(),
            'measured_training_started':False,'scope':condition+' only inside authorized B9/B10 sequence; no GitHub pull/fetch/push',
            'final_test_accessed':False}
    def save():(run/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    def execute(name,command):
        status['stage']=name;save();print(name,flush=True)
        with (run/'logs'/(name+'.log')).open('w') as f:
            subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    try:
        save();ids=[]
        base=json.loads((args.baseline/'metrics.json').read_text())
        assert base['condition']==primary and base['status']=='completed' and set(base['per_seed'])=={'0','1','2'}
        assert json.loads((args.baseline.parents[1]/'verification.json').read_text())['status']=='passed'
        assert json.loads((args.baseline.parents[1]/'status.json').read_text())['stage']==primary+'_finished'

        for name,digest in EXPECTED_SPLITS.items():
            p=ROOT/f'data/splits/{name}.csv';assert sha(p)==digest
            ids.extend(load_split(p)[0])
        assert len(ids)==2673 and len(set(ids))==2673
        for name,digest in EXPECTED_FEATURES.items():
            p=args.input_root/name;assert sha(p)==digest
            with np.load(p,allow_pickle=False) as f:
                assert f['dish_ids'].astype(str).tolist()==ids
                assert f['features'].shape==(2673,512) and np.isfinite(f['features']).all()
        assert not (ROOT/'data/splits/test.csv').exists()
        (run/'data-preflight.json').write_text(json.dumps({'status':'passed','canonical_split_sha256':EXPECTED_SPLITS,
             'feature_sha256':EXPECTED_FEATURES,'feature_shape':[2673,512],'dish_order_verified':True,
             'raw_images_loaded':False,'final_test_accessed':False},indent=2)+'\n')
        source_files=['B_nutrition_estimation/'+n for n in ('train_log_huber.py','train_energy_consistency.py',
                    'run_log_condition.py','compare_log_conditions.py','verify_log_condition.py',
                    'train_gated_residual.py','train_input_comparison.py','compare_input_conditions.py',
                    'compare_full_visual_clip.py','verify_b6_inputs.py')]+['src/evaluate.py','tests/test_b9_b10_targets_losses.py']
        environment={'git_head':commit,'git_status':git('status','--porcelain'),'git_remotes':git('remote'),
                     'python':platform.python_version(),'platform':platform.platform(),'cpu_count':os.cpu_count(),
                     'device':'cpu','threads':1,'precision':'float32',
                     'dependencies':{n:version(n) for n in ('torch','numpy')},
                     'source_sha256':{n:sha(ROOT/n) for n in source_files},
                     'protocol_sha256':sha(ROOT/'experiments'/protocol_folder/'protocol.json'),
                     'baseline_runtime_difference':'Primary adjacent baseline uses the same server runtime; historical B4 differs.',
                     'primary_baseline':{'condition':primary,'code_commit':base['code_commit'],
                         'sha256':{p.name:sha(p) for p in args.baseline.iterdir() if p.is_file() and p.suffix in ('.csv','.json')}},
                     'final_test_accessed':False}
        (run/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
        execute('unit_tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
        trainer='train_log_huber.py' if condition=='B9' else 'train_energy_consistency.py'
        common=[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation'/trainer),
                '--input-root',str(args.input_root),'--batch-size','32','--lr','0.001','--weight-decay','0.001','--threads','1']
        execute('smoke',common+['--output-root',str(run/'smoke'),'--epochs','1','--seeds','0'])
        smoke=json.loads((run/'smoke'/condition/'metrics.json').read_text())
        assert smoke['n_dev']==538 and smoke['per_seed']['0']['checkpoint_reload_verified']
        assert git('rev-parse','HEAD')==commit and git('status','--porcelain')==''
        status['measured_training_started']=True
        execute('train',common+['--output-root',str(run/'results'),'--epochs','30','--seeds','0','1','2'])
        execute('compare',[sys.executable,'-B',str(ROOT/'B_nutrition_estimation/compare_log_conditions.py'),condition,
                          '--candidate',str(run/'results'/condition),'--baseline',str(args.baseline),'--output',str(run/'comparison.json')])
        execute('verify',[sys.executable,'-B',str(ROOT/'B_nutrition_estimation/verify_log_condition.py'),condition,'--run-root',str(run),'--baseline',str(args.baseline)])
        execute('compile',[sys.executable,'-m','compileall','-q','B_nutrition_estimation','src','tests'])
        execute('whitespace',['git','diff','--check'])
        assert git('rev-parse','HEAD')==commit and git('status','--porcelain')=='' and git('remote')==''
        manifest={str(p.relative_to(run)):{'sha256':sha(p),'bytes':p.stat().st_size,'server_path':str(p)}
                  for p in sorted((run/'results'/condition/'checkpoints').glob('*.pt'))}
        assert len(manifest)==3
        (run/'artifact-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        status.update(stage=condition+'_finished',condition_complete=True,publication_waits_for_user=True,
                      source_unchanged=True,elapsed_seconds=time.time()-status['start_unix']);save()
        print(json.dumps(status,indent=2),flush=True)
    except BaseException as error:
        status.update(stage_failed=status['stage'],stage='failed',error=repr(error),elapsed_seconds=time.time()-status['start_unix']);save();raise


if __name__=='__main__':main()
