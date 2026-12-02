#!/usr/bin/env bash
set -Eeuo pipefail
ROOT14=/home/yuyf/cs539/b14-sequence-pairs-20261201
WS=$ROOT14/source
PY=/home/yuyf/cs539/b6-env/bin/python
OUT=$ROOT14/run
META=/home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv
PAIRS=$ROOT14/handoff/data/splits/train_sequence_pairs.csv
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0
test ! -e "$OUT"
mkdir "$OUT"
exec > >(tee -a "$OUT/train.log") 2>&1
trap 'code=$?; printf "failed exit=%s line=%s command=%s\n" "$code" "$LINENO" "$BASH_COMMAND" > "$OUT/FAILED.txt"; date -u +%FT%TZ >> "$OUT/FAILED.txt"; exit "$code"' ERR
date -u +%FT%TZ > "$OUT/started_utc.txt"
cd "$WS"
git rev-parse HEAD > "$OUT/workspace_commit.txt"
sha256sum B_nutrition_estimation/train_b14_sequence_pairs.py "$PAIRS" "$META" data/splits/train.csv data/splits/dev.csv > "$OUT/input-identities.txt"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv > "$OUT/gpu.txt"
"$PY" - <<'PY'
import hashlib,json,pathlib,platform,importlib.metadata
root=pathlib.Path('/home/yuyf/cs539'); out=root/'b14-sequence-pairs-20261201/run'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(root/'b14-sequence-pairs-20261201/handoff/data/splits/train_sequence_pairs.csv')=='1bffefc4154216adababcecbfffd252834dd020af1681f3c19c420830aa408b8'
assert sha(root/'b14-sequence-pairs-20261201/source/B_nutrition_estimation/train_b14_sequence_pairs.py')=='9a29b0fe03953881cf0f1cf1251588808a5a06f4797bcd43a24d1e1cffbc7c1c'
assert sha(root/'b13-composition-20261130/incoming/dish_metadata_cafe1.csv')=='881df31f27c2343d0ce219964527e0796f6ddadd60701ce6840fa801e8c2a960'
records={}
for base in ['b11-clip-vitb16-20261129','b12-mass-density-20261129','b13-composition-20261130']:
 for sub in ['source','run']:
  for p in sorted((root/base/sub).rglob('*')):
   if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts:
    h=hashlib.sha256()
    with p.open('rb') as f:
     for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    records[str(p)]=h.hexdigest()
(out/'protected-before.json').write_text(json.dumps(records,indent=2)+'\n')
(out/'environment.json').write_text(json.dumps({'python':platform.python_version(),'packages':{k:importlib.metadata.version(k) for k in ['torch','torchvision','open_clip_torch','numpy','Pillow']}},indent=2)+'\n')
print('Pair/script/metadata fingerprints passed. Protected earlier files:',len(records),flush=True)
PY
set -x
"$PY" -u -B B_nutrition_estimation/train_b14_sequence_pairs.py --self-test --metadata "$META" --pairs "$PAIRS" | tee "$OUT/self-test.log"
set +x
"$PY" - <<'PY'
import json,pathlib
d=json.loads(pathlib.Path('/home/yuyf/cs539/b14-sequence-pairs-20261201/run/self-test.log').read_text())
for key,value in {'self_test':'passed','train_dishes':2135,'pairs':2312,'pairs_with_food_added':2312,'chains':503,'n_ingredients':191,'pairs_file_sha256':'1bffefc4154216adababcecbfffd252834dd020af1681f3c19c420830aa408b8'}.items():assert d[key]==value,(key,d[key],value)
for key in ['change_loss_first_last','added_loss_first_last']:assert d[key][1]<d[key][0],(key,d[key])
print('All handoff self-test expectations verified',flush=True)
PY
COMMON=(--image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata "$META" --pairs "$PAIRS" --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --difference-weight 0.3 --added-weight 0.1)
set -x
"$PY" -u -B B_nutrition_estimation/train_b14_sequence_pairs.py "${COMMON[@]}" --output-root "$OUT/smoke" --epochs 1 --warmup-epochs 0 --seeds 0
set +x
"$PY" - <<'PY'
import json,pathlib
root=pathlib.Path('/home/yuyf/cs539'); d=json.loads((root/'b14-sequence-pairs-20261201/run/smoke/B14/metrics.json').read_text())
assert d['status']=='completed' and set(d['per_seed'])=={'0'}
assert d['n_train_pairs']==d['n_train_pairs_food_added']==2312
for v in d['per_seed'].values():
 assert v['checkpoint_reload_verified'] is True
 assert all(x is True for x in v['parameter_checks'].values()),v
b=json.loads((root/'b11-clip-vitb16-20261129/run/results/B11/metrics.json').read_text())
for key in ['original','crop']:assert b['inputs_sha256'][key]==d['inputs_sha256'][key]
print('Smoke validation passed; feature arrays match B11; full training starting',flush=True)
PY
set -x
"$PY" -u -B "$ROOT14/run_with_timestamps.py" "$PY" -u -B B_nutrition_estimation/train_b14_sequence_pairs.py "${COMMON[@]}" --output-root "$OUT/results" --epochs 30 --warmup-epochs 3 --seeds 0 1 2
set +x
"$PY" - <<'PY'
import hashlib,json,pathlib,csv
root=pathlib.Path('/home/yuyf/cs539/b14-sequence-pairs-20261201/run')
d=json.loads((root/'results/B14/metrics.json').read_text())
assert d['status']=='completed' and set(d['per_seed'])=={'0','1','2'}
assert d['n_train']==2135 and d['n_dev']==538 and d['n_train_pairs']==d['n_train_pairs_food_added']==2312 and d['n_ingredients']==191 and d['n_dev_pairs']==356
assert len(list(csv.DictReader((root/'results/B14/training_log.csv').open())))==90
for v in d['per_seed'].values():
 assert v['checkpoint_reload_verified'] is True
 assert all(x is True for x in v['parameter_checks'].values()),v
before=json.loads((root/'protected-before.json').read_text());failed=[]
for name,expected in before.items():
 p=pathlib.Path(name);h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 if h.hexdigest()!=expected:failed.append(name)
assert not failed,failed
(root/'validation.json').write_text(json.dumps({'status':'passed','protected_files_unchanged':len(before),'three_seeds_complete':True,'checkpoint_reloads_verified':True,'all_parameter_checks_passed':True,'ninety_epochs_verified':True},indent=2)+'\n')
print(json.dumps(d['summary'],indent=2),flush=True)
PY
date -u +%FT%TZ > "$OUT/finished_utc.txt"
printf '%s\n' completed > "$OUT/STATUS.txt"
