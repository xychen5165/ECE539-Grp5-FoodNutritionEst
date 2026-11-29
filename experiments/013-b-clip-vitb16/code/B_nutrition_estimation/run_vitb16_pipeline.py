"""Guarded server-only B11 ViT-B/16 feature regeneration and B6-matched training."""
import argparse
from importlib.metadata import version
import json,os,platform,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.verify_b6_inputs import sha


def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('input-root','run-root','features-root','clip-cache','reference-cache','b6-results'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.run_root.exists() or a.features_root.exists() or git('status','--porcelain') or git('remote'):
        p.error('Need new run/feature directories and clean server-only source with no remotes')
    if a.features_root.resolve()==a.input_root.resolve():p.error('Never overwrite B/32 inputs/features')
    a.run_root.mkdir(parents=True);run=a.run_root;(run/'logs').mkdir();commit=git('rev-parse','HEAD')
    status={'condition':'B11','stage':'preflight','git_head':commit,'start_unix':time.time(),
         'measured_training_started':False,'scope':'B11 ViT-B/16 substitution only; server-only; no local Git repository or GitHub writes',
         'final_test_accessed':False}
    def save():(run/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    def execute(name,command):
        status['stage']=name;save();print(name,flush=True)
        with (run/'logs'/(name+'.log')).open('w') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    try:
        save()
        weights=a.clip_cache/'ViT-B-16.pt';reference=a.reference_cache/'ViT-B-32.pt'
        assert sha(weights)=='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
        assert sha(reference)=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
        baseline=json.loads((a.b6_results/'metrics.json').read_text())
        assert baseline['status']=='completed' and baseline['condition']=='B6' and set(baseline['per_seed'])=={'0','1','2'}
        b6env=json.loads((a.b6_results.parents[1]/'environment.json').read_text())
        dependencies={n:version(n) for n in ('torch','torchvision','open_clip_torch','numpy','Pillow','timm','ftfy','regex','sentencepiece','protobuf','opencv-python-headless')}
        assert dependencies==b6env['dependencies']
        assert platform.python_version()==b6env['python'] and torch.cuda.get_device_name(0)==b6env['cuda_device']
        source_files=['train_vitb16_clip.py','extract_vitb16_features.py','preflight_vitb16.py','compare_vitb16.py',
            'verify_vitb16_results.py','run_vitb16_pipeline.py','train_two_block_clip.py','verify_b6_inputs.py',
            'train_input_comparison.py','extract_clip_features.py','compare_input_conditions.py','compare_full_visual_clip.py']
        env={'git_head':commit,'git_status':git('status','--porcelain'),'git_remotes':git('remote'),
            'python':platform.python_version(),'platform':platform.platform(),'cpu_count':os.cpu_count(),
            'dependencies':dependencies,'cuda_runtime':torch.version.cuda,'cuda_device':torch.cuda.get_device_name(0),
            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
            'float32_matmul_precision':torch.get_float32_matmul_precision(),
            'allow_tf32_matmul':torch.backends.cuda.matmul.allow_tf32,
            'source_sha256':{n:sha(ROOT/'B_nutrition_estimation'/n) for n in source_files},
            'tests_sha256':{'tests/test_b11_vitb16.py':sha(ROOT/'tests/test_b11_vitb16.py')},
            'evaluation_sha256':sha(ROOT/'src/evaluate.py'),
            'protocol_sha256':sha(ROOT/'experiments/013-b-clip-vitb16/protocol.json'),
            'checkpoint_sha256':sha(weights),'reference_checkpoint_sha256':sha(reference),
            'baseline_B6_training_environment_matches':True,
            'B6_source_sha256':b6env['source_sha256'],
            'B6_result_file_sha256':{p.name:sha(p) for p in a.b6_results.iterdir() if p.is_file() and p.suffix in ('.json','.csv')},
            'limitation':'Encoder/weights package changes, not patch size in isolation. B/32 feature cache was made in historical Colab; B/16 cache is freshly reencoded FP32 on this server.',
            'final_test_accessed':False}
        (run/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
        execute('verify_inputs',[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/verify_b6_inputs.py'),
                  '--input-root',str(a.input_root),'--output',str(run/'data-preflight.json')])
        os.environ['B11_CLIP_CACHE']=str(a.clip_cache);os.environ['B11_REFERENCE_CACHE']=str(a.reference_cache)
        execute('unit_tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
        assert 'skipped' not in (run/'logs/unit_tests.log').read_text().lower()
        execute('features',[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/extract_vitb16_features.py'),
            '--input-root',str(a.input_root),'--output-root',str(a.features_root),'--clip-cache',str(a.clip_cache)])
        features=json.loads((a.features_root/'feature-manifest.json').read_text())
        assert features['status']=='passed' and features['all_views_reencoded'] and features['feature_shape_each']==[2673,512]
        for name,row in features['features'].items():assert sha(a.features_root/f'clip_{name}.npz')==row['sha256']
        (run/'feature-manifest.json').write_text(json.dumps(features,indent=2)+'\n')
        execute('memory_preflight',[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/preflight_vitb16.py'),
            '--input-root',str(a.input_root),'--features',str(a.features_root),'--clip-cache',str(a.clip_cache),
            '--reference-cache',str(a.reference_cache),'--output',str(run/'memory-preflight.json')])
        assert json.loads((run/'memory-preflight.json').read_text())['status']=='passed'
        common=[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/train_vitb16_clip.py'),
            '--image-root',str(a.input_root),'--artifact-root',str(a.features_root),'--clip-cache',str(a.clip_cache),
            '--reference-clip-cache',str(a.reference_cache),'--batch-size','8','--accumulation-steps','4',
            '--head-lr','0.001','--clip-lr','0.00001','--weight-decay','0.001','--workers','2']
        execute('smoke',common+['--output-root',str(run/'smoke'),'--epochs','1','--warmup-epochs','0','--seeds','0'])
        smoke=json.loads((run/'smoke/B11/metrics.json').read_text())
        assert smoke['n_dev']==538 and smoke['per_seed']['0']['checkpoint_reload_verified']
        assert all(smoke['per_seed']['0']['parameter_checks'].values())
        assert git('rev-parse','HEAD')==commit and not git('status','--porcelain')
        status['measured_training_started']=True
        execute('train',common+['--output-root',str(run/'results'),'--epochs','30','--warmup-epochs','3','--seeds','0','1','2'])
        execute('compare',[sys.executable,'-B',str(ROOT/'B_nutrition_estimation/compare_vitb16.py'),
            '--b11-results',str(run/'results/B11'),'--b6-results',str(a.b6_results),'--output',str(run/'comparison.json')])
        execute('verify',[sys.executable,'-B',str(ROOT/'B_nutrition_estimation/verify_vitb16_results.py'),
            '--project',str(ROOT),'--results',str(run/'results/B11'),'--environment',str(run/'environment.json'),
            '--comparison',str(run/'comparison.json'),'--b6',str(a.b6_results),'--output',str(run/'verification.json')])
        assert json.loads((run/'verification.json').read_text())['status']=='passed'
        execute('compile',[sys.executable,'-m','compileall','-q','B_nutrition_estimation','src','tests'])
        execute('whitespace',['git','--no-pager','diff','--check'])
        assert git('rev-parse','HEAD')==commit and not git('status','--porcelain') and not git('remote')
        checkpoints={str(p.relative_to(run)):{'sha256':sha(p),'bytes':p.stat().st_size,'server_path':str(p)}
                     for p in sorted((run/'results/B11/checkpoints').glob('*.pt'))}
        assert len(checkpoints)==3
        manifest={'checkpoints':checkpoints,'official_vitb16':{'path':str(weights),'sha256':sha(weights),'bytes':weights.stat().st_size},
                  'reference_vitb32':{'path':str(reference),'sha256':sha(reference),'purpose':'Reconstruct fresh B6 initial head only'},
                  'features':features,'input_root':str(a.input_root),'final_test_accessed':False}
        (run/'artifact-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        status.update(stage='B11_finished',source_unchanged=True,stop_after_B11=True,
                      github_publication_performed=False,local_git_repository_modified=False,elapsed_seconds=time.time()-status['start_unix'])
        save();print(json.dumps(status,indent=2),flush=True)
    except BaseException as error:
        status.update(stage_failed=status['stage'],stage='failed',error=repr(error),elapsed_seconds=time.time()-status['start_unix']);save();raise


if __name__=='__main__':main()
