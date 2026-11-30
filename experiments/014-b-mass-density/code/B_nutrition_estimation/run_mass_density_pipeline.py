"""Run the frozen server-only B12 mass-density protocol under tmux."""
import argparse,json,os,platform,subprocess,sys,time,hashlib
from pathlib import Path
from importlib.metadata import version
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.verify_b6_inputs import sha
BASE=Path('/home/yuyf/cs539/b11-clip-vitb16-20261129')
INPUT=Path('/home/yuyf/cs539/b6-inputs')

def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);a=p.parse_args();run=a.run_root
    if run.exists() or git('status','--porcelain') or git('remote'):p.error('Need fresh output and clean source with no remotes')
    run.mkdir(parents=True);(run/'logs').mkdir();commit=git('rev-parse','HEAD');start=time.time()
    status={'condition':'B12','stage':'preflight','git_head':commit,'final_test_accessed':False,'formal_training_started':False,'start_unix':start}
    def save():(run/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    def execute(name,cmd):
        status['stage']=name;save();print(name,flush=True)
        with (run/'logs'/(name+'.log')).open('w') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    try:
        save();baseline=json.loads((BASE/'run/environment.json').read_text())
        dependencies={n:version(n) for n in baseline['dependencies']};assert dependencies==baseline['dependencies']
        assert platform.python_version()==baseline['python'] and torch.cuda.get_device_name(0)==baseline['cuda_device']
        assert sha(BASE/'clip-cache/ViT-B-16.pt')=='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
        assert sha(Path('/home/yuyf/cs539/b6-clip-cache/ViT-B-32.pt'))=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
        features=json.loads((BASE/'features/feature-manifest.json').read_text())
        for name,row in features['features'].items():assert sha(BASE/f'features/clip_{name}.npz')==row['sha256']
        for split,digest in [('train','0fe38b0f6ff50e7031dea091da19675a76adfba533e44e2bff3276cd9e5b9fbd'),('dev','c6462b3444676502915de5606891b4fbe162e248e186c3df7d7bd4d7ee179a31')]:assert sha(ROOT/f'data/splits/{split}.csv')==digest
        files=['B_nutrition_estimation/train_mass_density.py','B_nutrition_estimation/compare_mass_density.py','B_nutrition_estimation/run_mass_density_pipeline.py','B_nutrition_estimation/train_vitb16_clip.py','B_nutrition_estimation/train_two_block_clip.py','B_nutrition_estimation/compare_input_conditions.py','B_nutrition_estimation/compare_full_visual_clip.py','B_nutrition_estimation/extract_clip_features.py','B_nutrition_estimation/train_input_comparison.py','src/evaluate.py','tests/test_b12_mass_density.py','experiments/014-b-mass-density/protocol.json']
        env={'git_head':commit,'git_status':git('status','--porcelain'),'git_remotes':git('remote'),'dependencies':dependencies,'python':platform.python_version(),
             'cuda_device':torch.cuda.get_device_name(0),'cuda_runtime':torch.version.cuda,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
             'source_sha256':{f:sha(ROOT/f) for f in files},'baseline_B11_environment':str(BASE/'run/environment.json'),
             'B11_metrics_sha256':sha(BASE/'run/results/B11/metrics.json'),'feature_manifest':features,
             'treatment':'Mass-density product parameterization plus density auxiliary L1 with weight 0.25. Not isolated attribution to either change.',
             'head_initialization':'Same fresh B6 recipe weights as B11; positive output meanings change from totals to mass and densities.',
             'true_mass_at_inference':False,'final_test_accessed':False}
        (run/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
        execute('verify_inputs',[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/verify_b6_inputs.py'),'--input-root',str(INPUT),'--output',str(run/'data-preflight.json')])
        os.environ['B11_CLIP_CACHE']=str(BASE/'clip-cache');os.environ['B11_REFERENCE_CACHE']='/home/yuyf/cs539/b6-clip-cache'
        execute('unit_tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
        unitlog=(run/'logs/unit_tests.log').read_text();assert 'skipped' not in unitlog.lower() and 'Ran 24 tests' in unitlog
        common=[sys.executable,'-u','-B',str(ROOT/'B_nutrition_estimation/train_mass_density.py'),'--image-root',str(INPUT),'--artifact-root',str(BASE/'features'),
            '--clip-cache',str(BASE/'clip-cache'),'--reference-clip-cache','/home/yuyf/cs539/b6-clip-cache','--batch-size','8','--accumulation-steps','4',
            '--head-lr','.001','--clip-lr','.00001','--weight-decay','.001','--density-loss-weight','.25','--workers','2']
        execute('smoke',common+['--output-root',str(run/'smoke'),'--epochs','1','--warmup-epochs','0','--seeds','0'])
        smoke=json.loads((run/'smoke/B12/metrics.json').read_text());assert smoke['n_dev']==538 and smoke['per_seed']['0']['checkpoint_reload_verified'] and all(smoke['per_seed']['0']['parameter_checks'].values())
        assert git('rev-parse','HEAD')==commit and not git('status','--porcelain')
        status['formal_training_started']=True
        execute('train',common+['--output-root',str(run/'results'),'--epochs','30','--warmup-epochs','3','--seeds','0','1','2'])
        execute('verify_compare',[sys.executable,'-B',str(ROOT/'B_nutrition_estimation/compare_mass_density.py'),'--run-root',str(run)])
        assert json.loads((run/'verification.json').read_text())['status']=='passed'
        execute('compile',[sys.executable,'-m','compileall','-q','B_nutrition_estimation','src','tests'])
        execute('whitespace',['git','--no-pager','diff','--check'])
        assert git('rev-parse','HEAD')==commit and not git('status','--porcelain') and not git('remote')
        artifacts={str(f.relative_to(run)):{'sha256':sha(f),'bytes':f.stat().st_size} for f in (run/'results/B12/checkpoints').glob('*.pt')}
        assert len(artifacts)==3;(run/'checkpoint-manifest.json').write_text(json.dumps(artifacts,indent=2)+'\n')
        status.update(stage='B12_finished',elapsed_seconds=time.time()-start,source_unchanged=True,github_publication_performed=False,local_project_modified=False);save();print(json.dumps(status,indent=2),flush=True)
    except BaseException as error:
        status.update(stage_failed=status['stage'],stage='failed',error=repr(error),elapsed_seconds=time.time()-start);save();raise
if __name__=='__main__':main()
