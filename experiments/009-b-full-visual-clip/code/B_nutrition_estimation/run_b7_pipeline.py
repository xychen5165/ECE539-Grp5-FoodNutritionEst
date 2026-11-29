"""Run the gated B7-only workflow without any Git network operation."""
from __future__ import annotations
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.verify_b6_inputs import sha


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--clip-cache',type=Path,required=True)
    parser.add_argument('--b6-results',type=Path,required=True)
    parser.add_argument('--b5-results',type=Path,required=True)
    args=parser.parse_args()
    run=args.run_root
    if run.exists() or git('status','--porcelain'):
        parser.error('Use a fresh run root and a clean local source snapshot')
    if git('remote'):
        parser.error('This offline B7 snapshot must have no Git remotes')
    run.mkdir(parents=True); (run/'logs').mkdir()
    commit=git('rev-parse','HEAD')
    status={'experiment':'B7','stage':'preflight','git_head':commit,'start_unix':time.time(),
            'measured_training_started':False,'scope':'B7 only; no B8-B10; no GitHub pull/push',
            'final_test_accessed':False}

    def save():
        (run/'status.json').write_text(json.dumps(status,indent=2)+'\n')

    def execute(name,command,allow_oom=False):
        status['stage']=name; save(); print(name,flush=True)
        with (run/'logs'/(name+'.log')).open('w') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode and not (allow_oom and result.returncode==42):
            raise subprocess.CalledProcessError(result.returncode,command)
        return result.returncode

    compare=[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/compare_full_visual_clip.py'),
             '--b6-results',str(args.b6_results),'--b5-results',str(args.b5_results)]
    try:
        save()
        execute('gate',compare+['--output',str(run/'gate.json')])
        gate=json.loads((run/'gate.json').read_text())
        if gate['status']!='passed':
            status.update(stage='not_run_prespecified_gate_failed',elapsed_seconds=time.time()-status['start_unix'])
            save(); return
        if gate['selected_baseline']!='B6':
            raise ValueError('The predeclared B6 source is no longer the better baseline; do not silently change protocol')
        weights=args.clip_cache/'ViT-B-32.pt'
        if sha(weights)!='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af':
            raise ValueError('Official base checkpoint changed')
        source_names=['train_full_visual_clip.py','preflight_full_visual_clip.py',
                      'compare_full_visual_clip.py','run_b7_pipeline.py','verify_b6_inputs.py',
                      'train_two_block_clip.py','train_clip_finetune.py']
        environment={'git_head':commit,'git_status':git('status','--porcelain'),
                     'git_remotes':git('remote'),'base_snapshot_commit':'b45165e6824513989a65cad6edab3deb210ff9fc',
                     'python':platform.python_version(),'platform':platform.platform(),
                     'cuda_runtime':torch.version.cuda,'cuda_device':torch.cuda.get_device_name(0),
                     'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                     'cpu_count':os.cpu_count(),
                     'dependencies':{name:version(name) for name in ['torch','torchvision','open_clip_torch',
                         'numpy','Pillow','timm','ftfy','regex','sentencepiece','protobuf','opencv-python-headless']},
                     'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total',
                                                    '--format=csv,noheader'],text=True).strip(),
                     'source_sha256':{name:sha(ROOT/'B_nutrition_estimation'/name) for name in source_names},
                     'clip_checkpoint_sha256':sha(weights),'final_test_accessed':False,
                     'baseline_environment_note':'B6 used the same server environment and physical GPU 0; B4 was historical Colab.'}
        (run/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
        execute('unit_tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
        preflight=[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/preflight_full_visual_clip.py'),
                   '--input-root',str(args.input_root),'--clip-cache',str(args.clip_cache)]
        code=execute('memory_batch8',preflight+['--batch-size','8','--output',str(run/'memory-batch8.json')],allow_oom=True)
        batch,accumulation=8,4
        if code==42:
            execute('memory_batch4',preflight+['--batch-size','4','--output',str(run/'memory-batch4.json')])
            batch,accumulation=4,8
        frozen={'condition':'B7','code_commit':commit,'protocol_sha256':sha(ROOT/'experiments/009-b-full-visual-clip/protocol.json'),
                'epochs':30,'warmup_epochs':3,'seeds':[0,1,2],'head_lr':.001,'clip_lr':.000001,
                'weight_decay':.001,'batch_size':batch,'accumulation_steps':accumulation,
                'effective_batch_size':32,'selected_baseline':'B6',
                'memory_decision_before_smoke_or_measured_dev_scores':True,
                'initialization':'official pretrained CLIP; not the already-trained B6 checkpoint',
                'final_test_accessed':False}
        (run/'protocol-frozen.json').write_text(json.dumps(frozen,indent=2)+'\n')
        execute('verify_inputs',[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/verify_b6_inputs.py'),
                '--input-root',str(args.input_root),'--output',str(run/'data-preflight.json')])
        common=[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/train_full_visual_clip.py'),
                '--image-root',str(args.input_root),'--artifact-root',str(args.input_root),
                '--clip-cache',str(args.clip_cache),'--batch-size',str(batch),'--accumulation-steps',str(accumulation),
                '--head-lr','0.001','--clip-lr','0.000001','--weight-decay','0.001']
        execute('smoke',common+['--output-root',str(run/'smoke'),'--epochs','1','--warmup-epochs','0','--seeds','0'])
        smoke=json.loads((run/'smoke/B7/metrics.json').read_text())
        assert smoke['n_dev']==538 and smoke['per_seed']['0']['checkpoint_reload_verified']
        assert all(smoke['per_seed']['0']['parameter_checks'].values())
        if git('rev-parse','HEAD')!=commit or git('status','--porcelain'):
            raise ValueError('Source changed before measured training')
        status['measured_training_started']=True
        execute('train',common+['--output-root',str(run/'results'),'--epochs','30','--warmup-epochs','3','--seeds','0','1','2'])
        metrics=json.loads((run/'results/B7/metrics.json').read_text())
        assert set(metrics['per_seed'])=={'0','1','2'} and metrics['n_train']==2135 and metrics['n_dev']==538
        assert metrics['parameter_counts']=={'head':66309,'selected_visual':87849216}
        assert all(row['checkpoint_reload_verified'] and all(row['parameter_checks'].values())
                   for row in metrics['per_seed'].values())
        execute('compare',compare+['--b7-results',str(run/'results/B7'),'--output',str(run/'comparison.json')])
        execute('compile',[sys.executable,'-m','compileall','-q','B_nutrition_estimation','src','tests'])
        execute('whitespace',['git','diff','--check'])
        if git('status','--porcelain') or git('rev-parse','HEAD')!=commit:
            raise ValueError('Measured source changed')
        manifest={}
        for path in sorted((run/'results/B7/checkpoints').glob('*.pt')):
            manifest[str(path.relative_to(run))]={'sha256':sha(path),'bytes':path.stat().st_size,
                                                 'location':str(path)}
        (run/'artifact-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        status.update(stage='B7_finished',stop_after_B7=True,B8_B10_started=False,
                      source_unchanged=True,elapsed_seconds=time.time()-status['start_unix'])
        save(); print(json.dumps(status,indent=2),flush=True)
    except BaseException as error:
        status.update(stage_failed=status['stage'],stage='failed',error=repr(error),
                      elapsed_seconds=time.time()-status['start_unix'])
        save(); raise


if __name__=='__main__':
    main()
