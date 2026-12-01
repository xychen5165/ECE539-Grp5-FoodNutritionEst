#!/usr/bin/env bash
set -Eeuo pipefail
ROOT13=/home/yuyf/cs539/b13-composition-20261130
WS=$ROOT13/source
PY=/home/yuyf/cs539/b6-env/bin/python
OUT=$ROOT13/run
META=$ROOT13/incoming/dish_metadata_cafe1.csv
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0
test ! -e "$OUT"
mkdir "$OUT"
exec > >(tee -a "$OUT/train.log") 2>&1
trap 'code=$?; printf "failed exit=%s line=%s command=%s\n" "$code" "$LINENO" "$BASH_COMMAND" > "$OUT/FAILED.txt"; date -u +%FT%TZ >> "$OUT/FAILED.txt"; exit "$code"' ERR
date -u +%FT%TZ > "$OUT/started_utc.txt"
cd "$WS"
git rev-parse HEAD > "$OUT/workspace_commit.txt"
sha256sum B_nutrition_estimation/train_b13_composition.py "$META" data/splits/train.csv data/splits/dev.csv > "$OUT/input-identities.txt"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv > "$OUT/gpu.txt"
"$PY" - <<'PY'
import hashlib, json, pathlib, platform, importlib.metadata
root=pathlib.Path('/home/yuyf/cs539')
records={}
for folder in ['b11-clip-vitb16-20261129/source','b11-clip-vitb16-20261129/run','b12-mass-density-20261129/source','b12-mass-density-20261129/run']:
 for p in sorted((root/folder).rglob('*')):
  if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts:
   h=hashlib.sha256()
   with p.open('rb') as f:
    for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
   records[str(p)]=h.hexdigest()
out=root/'b13-composition-20261130/run'
(out/'protected-before.json').write_text(json.dumps(records,indent=2)+'\n')
env={'python':platform.python_version(),'packages':{k:importlib.metadata.version(k) for k in ['torch','torchvision','open_clip_torch','numpy','Pillow']}}
(out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
print('Protected earlier files:',len(records),flush=True)
PY
printf '%s\n' 'B13 self-test starting'
set -x
"$PY" -u -B B_nutrition_estimation/train_b13_composition.py --self-test --metadata "$META" | tee "$OUT/self-test.log"
set +x
"$PY" - <<'PY'
import json,pathlib
d=json.loads(pathlib.Path('/home/yuyf/cs539/b13-composition-20261130/run/self-test.log').read_text())
assert d['self_test']=='passed' and d['n_ingredients']==191,d
assert d['train_dishes']==2135 and d['dev_dishes']==538,d
PY
COMMON=(--image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata "$META" --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --ingredient-weight 0.1)
set -x
"$PY" -u -B B_nutrition_estimation/train_b13_composition.py "${COMMON[@]}" --output-root "$OUT/smoke" --epochs 1 --warmup-epochs 0 --seeds 0
set +x
"$PY" - <<'PY'
import json,pathlib
p=pathlib.Path('/home/yuyf/cs539/b13-composition-20261130/run/smoke/B13/metrics.json')
d=json.loads(p.read_text()); assert d['status']=='completed'
assert set(d['per_seed'])=={'0'}
for v in d['per_seed'].values():
 assert v['checkpoint_reload_verified'] is True
 assert all(x is True for x in v['parameter_checks'].values()),v
print('Smoke validation passed; full training starting',flush=True)
PY
date -u +%FT%TZ > "$OUT/full_started_utc.txt"
set -x
"$PY" -u -B B_nutrition_estimation/train_b13_composition.py "${COMMON[@]}" --output-root "$OUT/results" --epochs 30 --warmup-epochs 3 --seeds 0 1 2
set +x
"$PY" - <<'PY'
import hashlib,json,pathlib
root=pathlib.Path('/home/yuyf/cs539/b13-composition-20261130/run')
d=json.loads((root/'results/B13/metrics.json').read_text())
assert d['status']=='completed' and set(d['per_seed'])=={'0','1','2'}
assert d['n_ingredients']==191 and d['n_train']==2135 and d['n_dev']==538
for v in d['per_seed'].values():
 assert v['checkpoint_reload_verified'] is True
 assert all(x is True for x in v['parameter_checks'].values()),v
before=json.loads((root/'protected-before.json').read_text()); failed=[]
for name,expected in before.items():
 p=pathlib.Path(name); h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 if h.hexdigest()!=expected: failed.append(name)
assert not failed,failed
(root/'validation.json').write_text(json.dumps({'status':'passed','protected_files_unchanged':len(before),'three_seeds_complete':True,'checkpoint_reloads_verified':True,'all_parameter_checks_passed':True},indent=2)+'\n')
print(json.dumps(d['summary'],indent=2),flush=True)
PY
date -u +%FT%TZ > "$OUT/finished_utc.txt"
printf '%s\n' completed > "$OUT/STATUS.txt"
