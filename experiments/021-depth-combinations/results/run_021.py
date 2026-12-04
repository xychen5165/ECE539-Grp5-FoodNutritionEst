from pathlib import Path
import csv,datetime,hashlib,importlib.metadata,json,os,platform,re,shutil,subprocess,sys,traceback

ROOT=Path('/home/yuyf/cs539/b15-depth-20261202');WS=ROOT/'source'
PY='/home/yuyf/cs539/b6-env/bin/python'
SERVER=ROOT.parent;INPUTS=SERVER/'b6-inputs';B11=SERVER/'b11-clip-vitb16-20261129'
META=SERVER/'b13-composition-20261130/incoming/dish_metadata_cafe1.csv'
DEPTH=ROOT/'handoff/data/splits/train_dev_depth_features.csv';PAIRS=ROOT/'handoff/data/splits/train_sequence_pairs.csv'
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1')
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
state={'status':'preparing','steps':{},'completed_variants':[],'started_utc':now(),'retries':[]}
def save(): (ROOT/'status.json').write_text(json.dumps(state,indent=2)+'\n')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
class MissingEnvironment(Exception):pass
def execute(name,args,logname):
    state.update(status='running',current_step=name)
    item={'command':args,'cwd':str(WS),'started_utc':now(),'log':str(ROOT/logname),'retries':0}
    state['steps'][name]=item;save();print('START',name,flush=True)
    missing=False
    with (ROOT/logname).open('x') as log,(ROOT/(name+'_epochs.jsonl')).open('x') as events:
        p=subprocess.Popen(args,cwd=WS,env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in p.stdout:
            stamp=now();log.write(line);log.flush();print(line,end='',flush=True)
            if 'ModuleNotFoundError:' in line or 'ImportError:' in line:missing=True
            m=re.match(r'^(B1[567]) seed (\d+) epoch (\d+)/(\d+):',line)
            if m:events.write(json.dumps({'observed_utc':stamp,'variant':m[1],'seed':int(m[2]),'epoch':int(m[3]),'epochs':int(m[4])})+'\n');events.flush()
        code=p.wait()
    item.update(finished_utc=now(),exit_code=code,status='completed' if code==0 else 'failed');save()
    if missing:raise MissingEnvironment(name+': missing import; no package changes permitted')
    return code==0
def check_metrics(path,seeds):
    d=json.loads(path.read_text());assert d['status']=='completed' and set(d['per_seed'])==set(map(str,seeds))
    assert d['n_train']==2135 and d['n_dev']==538 and len(d['depth_names'])==16
    for v in d['per_seed'].values():
        assert v['checkpoint_reload_verified'] is True
        assert all(x is True for x in v['parameter_checks'].values())
    base=json.loads((B11/'run/results/B11/metrics.json').read_text())
    for k in ['original','crop']:assert d['inputs_sha256'][k]==base['inputs_sha256'][k]
    assert d['inputs_sha256']['depth']==sha(DEPTH) and d['inputs_sha256']['pairs']==sha(PAIRS)
    return d
def finish_hashes():
    before=json.loads((ROOT/'protected-before.json').read_text());after={}
    for folder in [B11/'run',SERVER/'b13-composition-20261130/run']:
        for p in sorted(folder.rglob('*')):
            if p.is_file():after[str(p)]=sha(p)
    (ROOT/'protected-after.json').write_text(json.dumps(after,indent=2)+'\n')
    changed=[p for p in set(before)|set(after) if before.get(p)!=after.get(p)]
    result={'status':'passed' if not changed else 'failed','files_before':len(before),'files_after':len(after),'all_hashes_unchanged':not changed,'changed':changed,'checked_utc':now()}
    (ROOT/'protected-check.json').write_text(json.dumps(result,indent=2)+'\n');state['protected_check']=result
    if changed:state['status']='stopped_protected_files_changed'

try:
    expected={'experiments/019-similar-dish-lookup/code/export_b11_features.py':'4625361183c9ae0fb5ad4356ed1783f4c30db34b06964a938cdda16b467b6ac1','experiments/021-depth-combinations/code/train_b15_depth.py':'64e590c37e4f2bab4861f4d23f7030f19bb0a0fac095ad00f48841ea4741094a','data/splits/train_dev_depth_features.csv':'5cfce1a9d156e9211701536e7e266a0c48adc76c5da55f0ce90c0c299762fa05','data/splits/train_sequence_pairs.csv':'1bffefc4154216adababcecbfffd252834dd020af1681f3c19c420830aa408b8'}
    for name,value in expected.items():assert sha(ROOT/'handoff'/name)==value,(name,'hash mismatch')
    for name in ['export_b11_features.py','train_b15_depth.py']:
        key=next(k for k in expected if k.endswith('/'+name));assert sha(WS/'B_nutrition_estimation'/name)==expected[key]
    assert sha(META)=='881df31f27c2343d0ce219964527e0796f6ddadd60701ce6840fa801e8c2a960'
    env={'python':platform.python_version(),'packages':{n:importlib.metadata.version(n) for n in ['torch','torchvision','open_clip_torch','numpy','Pillow']},'CUDA_VISIBLE_DEVICES':'0','workspace_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=WS,text=True).strip()}
    env['gpu_query']=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version,memory.total','--format=csv'],text=True)
    (ROOT/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    base=['--image-root',str(INPUTS),'--artifact-root',str(B11/'features'),'--clip-cache',str(B11/'clip-cache'),'--reference-clip-cache',str(SERVER/'b6-clip-cache')]
    for model,folder in [('B11',B11/'run/results/B11'),('B13',SERVER/'b13-composition-20261130/run/results/B13')]:
        ok=execute('export_'+model,[PY,'-u','-B','B_nutrition_estimation/export_b11_features.py','--model',model,*base,'--checkpoints',str(folder/'checkpoints'),'--saved-predictions',str(folder),'--output',str(ROOT/'exports')],'export_'+model+'.log')
        if not ok and (ROOT/'exports/export_check.json').exists():shutil.copyfile(ROOT/'exports/export_check.json',ROOT/f'exports/export_check_{model.lower()}_failed.json')
    train=[PY,'-u','-B','B_nutrition_estimation/train_b15_depth.py']
    inputs=['--metadata',str(META),'--depth',str(DEPTH),'--pairs',str(PAIRS)]
    if not execute('self_test',train+['--self-test',*inputs],'self-test.log'):raise RuntimeError('Self-test failed; Part 2 stopped')
    check=json.loads((ROOT/'self-test.log').read_text())
    assert check['self_test']=='passed' and check['depth_numbers']==16 and check['depth_sha256_ok'] is True and check['pairs']==2312 and check['n_ingredients']==191
    for v in ['B15','B16','B17']:assert check[v]['loss_first_last'][1]<check[v]['loss_first_last'][0],v
    common=[*base,*inputs,'--batch-size','8','--accumulation-steps','4','--head-lr','0.001','--clip-lr','0.00001','--weight-decay','0.001','--workers','2']
    smoke_passed=[]
    for variant in ['B15','B16','B17']:
        out=ROOT/'run'/('smoke-'+variant)
        ok=execute('smoke_'+variant,train+['--variant',variant,*common,'--output-root',str(out),'--epochs','1','--warmup-epochs','0','--seeds','0'],'smoke_'+variant+'.log')
        if not ok:continue
        try:check_metrics(out/variant/'metrics.json',[0])
        except Exception:
            state['steps']['smoke_'+variant]['status']='failed_validation';state['steps']['smoke_'+variant]['validation_error']=traceback.format_exc();save();continue
        smoke_passed.append(variant)
    for variant in ['B15','B16','B17']:
        if variant not in smoke_passed:state['steps']['full_'+variant]={'status':'skipped','reason':'smoke did not pass'};save();continue
        ok=execute('full_'+variant,train+['--variant',variant,*common,'--output-root',str(ROOT/'run/results'),'--epochs','30','--warmup-epochs','3','--seeds','0','1','2'],'train_'+variant+'.log')
        if not ok:continue
        try:check_metrics(ROOT/'run/results'/variant/'metrics.json',[0,1,2])
        except Exception:
            state['steps']['full_'+variant]['status']='failed_validation';state['steps']['full_'+variant]['validation_error']=traceback.format_exc();save();continue
        state['completed_variants'].append(variant);save()
    state['status']='completed_steps'
except Exception:
    state['status']='stopped';state['error']=traceback.format_exc();print(state['error'],flush=True)
finally:
    try:finish_hashes()
    except Exception:state['hash_check_error']=traceback.format_exc();state['status']='stopped_hash_check_error'
    state['finished_utc']=now();save();print('FINAL_STATUS',json.dumps(state,indent=2),flush=True)
