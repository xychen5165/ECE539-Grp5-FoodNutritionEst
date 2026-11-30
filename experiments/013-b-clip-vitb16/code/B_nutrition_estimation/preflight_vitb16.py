"""Train-only real-batch ViT-B/16 memory and frozen/update checks."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.train_vitb16_clip import build_seeded_model,selected_visual_parameters,parameter_fingerprint,PairedImages
from src.evaluate import load_split


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root',type=Path,required=True);p.add_argument('--features',type=Path,required=True)
    p.add_argument('--clip-cache',type=Path,required=True);p.add_argument('--reference-cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();start=time.perf_counter()
    ids,_,labels=load_split(ROOT/'data/splits/train.csv');assert len(ids)==2135
    arrays=[]
    for name in ('original','crop'):
        with np.load(a.features/f'clip_{name}.npz',allow_pickle=False) as f:arrays.append(f['features'][:2135].copy())
    original,crop=arrays
    clip,model,preprocess,head=build_seeded_model(0,original.mean(0),original.std(0)+1e-6,
          crop.mean(0),crop.std(0)+1e-6,a.clip_cache,a.reference_cache)
    selected=selected_visual_parameters(model.visual);names={n for n,_ in selected}
    frozen=[(n,p) for n,p in model.visual.named_parameters() if n not in names]
    text=[(n,p) for n,p in clip.named_parameters() if not n.startswith('visual.')]
    frozen_before=parameter_fingerprint(frozen);text_before=parameter_fingerprint(text)
    before={n:p.detach().cpu().clone() for n,p in selected}
    model.set_clip_trainable(True)
    assert {n for n,p in model.visual.named_parameters() if p.requires_grad}==names
    dataset=PairedImages(ids[:8],labels[:8]/labels.mean(0).astype(np.float32),a.input_root,preprocess)
    x,c,y,_=next(iter(DataLoader(dataset,batch_size=8)))
    optimizer=torch.optim.AdamW([{'params':list(model.head_parameters()),'lr':.001},
         {'params':[p for _,p in selected],'lr':.00001}],weight_decay=.001)
    text_ids={id(p) for _,p in text}
    assert not text_ids.intersection(id(p) for g in optimizer.param_groups for p in g['params'])
    scaler=torch.amp.GradScaler('cuda');torch.cuda.reset_peak_memory_stats();model.train()
    with torch.autocast(device_type='cuda',dtype=torch.float16):
        prediction=model(x.cuda(),c.cuda(),True);loss=torch.nn.functional.l1_loss(prediction,y.cuda())
    assert torch.isfinite(loss)
    scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();torch.cuda.synchronize()
    changed=[n for n,p in selected if not torch.equal(p.detach().cpu(),before[n])]
    assert all(any(n.startswith(f'transformer.resblocks.{b}.') for n in changed) for b in (10,11))
    assert frozen_before==parameter_fingerprint(frozen) and text_before==parameter_fingerprint(text)
    report={'status':'passed','physical_batch':8,'formal_accumulation_steps':4,'development_labels_read':False,
       'final_test_accessed':False,'model':'ViT-B-16','patch_grid':[14,14],'output_shape':list(prediction.shape),
       'selected_visual_parameters':14570496,'head_parameters':66309,'reference_initial_head_sha256':head,
       'frozen_visual_unchanged':True,'text_tower_unchanged':True,'optimizer_excludes_text':True,
       'both_selected_blocks_updated':True,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
       'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'loss':float(loss.detach()),'seconds':time.perf_counter()-start}
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
