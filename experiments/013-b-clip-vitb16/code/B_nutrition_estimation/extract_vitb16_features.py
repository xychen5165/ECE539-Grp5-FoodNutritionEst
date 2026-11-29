"""Encode canonical train/dev original/crop RGBs with frozen official ViT-B/16."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import open_clip
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from B_nutrition_estimation.train_two_block_clip import PairedImages,sha256
from src.evaluate import load_split


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--clip-cache',type=Path,required=True)
    args=parser.parse_args()
    if args.output_root.exists():parser.error('Use a new feature-cache directory')
    if not torch.cuda.is_available():parser.error('CUDA required for this frozen protocol')
    train_ids,_,_=load_split(ROOT/'data/splits/train.csv');dev_ids,_,_=load_split(ROOT/'data/splits/dev.csv')
    ids=train_ids+dev_ids;assert len(train_ids)==2135 and len(dev_ids)==538 and len(set(ids))==2673
    weight=args.clip_cache/'ViT-B-16.pt'
    assert sha256(weight)=='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
    torch.manual_seed(0)
    clip,_,preprocess=open_clip.create_model_and_transforms('ViT-B-16',pretrained='openai',cache_dir=str(args.clip_cache))
    assert clip.visual.conv1.kernel_size==(16,16) and clip.visual.positional_embedding.shape[0]==197
    clip.cuda().eval()
    for p in clip.parameters():p.requires_grad=False
    dataset=PairedImages(ids,np.zeros((2673,5),dtype=np.float32),args.input_root,preprocess)
    loader=DataLoader(dataset,batch_size=32,num_workers=2,pin_memory=True,persistent_workers=True)
    original=np.empty((2673,512),np.float32);crop=np.empty_like(original);started=time.perf_counter()
    with torch.inference_mode():
        for i,(original_batch,crop_batch,_,indices) in enumerate(loader,1):
            for batch,array in ((original_batch,original),(crop_batch,crop)):
                values=clip.encode_image(batch.cuda(non_blocking=True),normalize=False)
                assert values.dtype==torch.float32
                array[indices.numpy()]=values.cpu().numpy()
            if i%10==0 or i==len(loader):print(f'ViT-B/16 encoded {min(i*32,2673)}/2673 paired views',flush=True)
    args.output_root.mkdir()
    records={}
    for name,values in (('original',original),('crop',crop)):
        assert values.shape==(2673,512) and np.isfinite(values).all()
        with np.load(args.input_root/f'clip_{name}.npz',allow_pickle=False) as f:
            assert f['dish_ids'].astype(str).tolist()==ids
            difference=float(np.abs(values-f['features']).mean());assert difference>1e-6
        settings={'model':'ViT-B-16','pretrained':'openai','view':name,'precision':'float32',
                  'n_train':2135,'n_dev':538,'normalized_embedding':False,'device':'cuda:0',
                  'preprocessing':str(preprocess),'checkpoint_sha256':sha256(weight),
                  'input_manifest_sha256':sha256(args.input_root/'crop_metadata.json')}
        path=args.output_root/f'clip_{name}.npz'
        np.savez(path,dish_ids=np.array(ids),features=values,settings=json.dumps(settings))
        records[name]={'sha256':sha256(path),'bytes':path.stat().st_size,'mean_absolute_difference_from_B32':difference,
             'train_mean_sha256':__import__('hashlib').sha256(values[:2135].mean(0).tobytes()).hexdigest(),
             'train_std_sha256':__import__('hashlib').sha256((values[:2135].std(0)+1e-6).tobytes()).hexdigest()}
    report={'status':'passed','model':'ViT-B-16','checkpoint_sha256':sha256(weight),'n_train':2135,'n_dev':538,
            'feature_shape_each':[2673,512],'precision':'float32','normalize_embedding':False,
            'all_views_reencoded':True,'only_train_fits_normalization':True,'final_test_accessed':False,
            'features':records,'seconds':time.perf_counter()-started}
    (args.output_root/'feature-manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
