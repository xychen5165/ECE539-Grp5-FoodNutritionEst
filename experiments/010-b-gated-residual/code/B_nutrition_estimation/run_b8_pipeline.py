"""Server-local B8 smoke, three seeds, paired comparison and verification only."""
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
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--run-root',type=Path,required=True);args=parser.parse_args()
    if args.run_root.exists() or git('status','--porcelain') or git('remote'):
        parser.error('Need a fresh run root and a clean server-local source with no remotes')
    run=args.run_root;run.mkdir(parents=True);(run/'logs').mkdir();commit=git('rev-parse','HEAD')
    status={'condition':'B8','stage':'preflight','git_head':commit,'start_unix':time.time(),
            'measured_training_started':False,'scope':'B8 only; no B9/B10 or GitHub pull/fetch/push',
            'final_test_accessed':False}
    def save():(run/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    def execute(name,command):
        status['stage']=name;save();print(name,flush=True)
        with (run/'logs'/(name+'.log')).open('w') as f:
            subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    try:
        save();ids=[]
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
        source_files=['B_nutrition_estimation/'+n for n in ('train_gated_residual.py','run_b8_pipeline.py',
                    'compare_gated_residual.py','verify_gated_residual_results.py','train_crop_comparison.py',
                    'train_input_comparison.py','compare_input_conditions.py')]+['src/evaluate.py','tests/test_b8_gated_residual.py']
        environment={'git_head':commit,'git_status':git('status','--porcelain'),'git_remotes':git('remote'),
                     'python':platform.python_version(),'platform':platform.platform(),'cpu_count':os.cpu_count(),
                     'device':'cpu','threads':1,'precision':'float32',
                     'dependencies':{n:version(n) for n in ('torch','numpy')},
                     'source_sha256':{n:sha(ROOT/n) for n in source_files},
                     'protocol_sha256':sha(ROOT/'experiments/010-b-gated-residual/protocol.json'),
                     'baseline_runtime_difference':'B4 historical Colab; B8 server CPU/Python/PyTorch/thread settings differ.',
                     'final_test_accessed':False}
        (run/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
        execute('unit_tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
        common=[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/train_gated_residual.py'),
                '--input-root',str(args.input_root),'--batch-size','32','--lr','0.001','--weight-decay','0.001','--threads','1']
        execute('smoke',common+['--output-root',str(run/'smoke'),'--epochs','1','--seeds','0'])
        smoke=json.loads((run/'smoke/B8/metrics.json').read_text())
        assert smoke['n_dev']==538 and smoke['per_seed']['0']['checkpoint_reload_verified']
        assert git('rev-parse','HEAD')==commit and git('status','--porcelain')==''
        status['measured_training_started']=True
        execute('train',common+['--output-root',str(run/'results'),'--epochs','30','--seeds','0','1','2'])
        execute('compare',[sys.executable,'-B',str(ROOT/'B_nutrition_estimation/compare_gated_residual.py'),
                          '--b8-results',str(run/'results/B8'),'--output',str(run/'comparison.json')])
        execute('verify',[sys.executable,'-B',str(ROOT/'B_nutrition_estimation/verify_gated_residual_results.py'),'--run-root',str(run)])
        execute('compile',[sys.executable,'-m','compileall','-q','B_nutrition_estimation','src','tests'])
        execute('whitespace',['git','diff','--check'])
        assert git('rev-parse','HEAD')==commit and git('status','--porcelain')=='' and git('remote')==''
        manifest={str(p.relative_to(run)):{'sha256':sha(p),'bytes':p.stat().st_size,'server_path':str(p)}
                  for p in sorted((run/'results/B8/checkpoints').glob('*.pt'))}
        assert len(manifest)==3
        (run/'artifact-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        status.update(stage='B8_finished',stop_after_B8=True,B9_B10_started=False,
                      source_unchanged=True,elapsed_seconds=time.time()-status['start_unix']);save()
        print(json.dumps(status,indent=2),flush=True)
    except BaseException as error:
        status.update(stage_failed=status['stage'],stage='failed',error=repr(error),elapsed_seconds=time.time()-status['start_unix']);save();raise


if __name__=='__main__':main()
