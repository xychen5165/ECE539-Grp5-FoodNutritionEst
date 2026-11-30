from pathlib import Path
import json,hashlib,time
from open_clip.pretrained import download_pretrained_from_url
root=Path(__file__).resolve().parent
info=json.loads((root/'weight-source.json').read_text());start=time.time()
path=Path(download_pretrained_from_url(info['official_config']['url'],cache_dir=str(root/'clip-cache')))
digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==info['expected_sha256']
result={'status':'passed','model':'ViT-B-16','weights':'openai','sha256':digest,'bytes':path.stat().st_size,'path':str(path),'seconds':time.time()-start}
(root/'weight-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
