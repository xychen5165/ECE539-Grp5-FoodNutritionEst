"""Dev-selected, image-only neighboring-food sensitivity test of retained B11."""
from pathlib import Path
import csv,hashlib,json,sys,time
import numpy as np
from PIL import Image
import open_clip,torch
from torch.utils.data import DataLoader
ROOT=Path('/home/yuyf/cs539/b12-mass-density-20261129');BASE=Path('/home/yuyf/cs539/b11-clip-vitb16-20261129');INPUT=Path('/home/yuyf/cs539/b6-inputs')
sys.path.insert(0,str(ROOT/'source'))
from B_nutrition_estimation.train_vitb16_clip import B11Model,PairedImages,predict
from B_nutrition_estimation.extract_clip_features import pad_to_square
from src.evaluate import load_split,TARGETS,normalized_nutrient_mae

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    out=ROOT/'neighbor-diagnostic'
    if out.exists():raise FileExistsError('Use a fresh diagnostic directory; never overwrite failed evidence')
    out.mkdir();(out/'interventions').mkdir();start=time.time();protocol=json.loads((ROOT/'neighbor-protocol.json').read_text())
    status={'stage':'preflight','condition':'D1_neighbor_sensitivity','final_test_accessed':False,'training_performed':False}
    def save():(out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    try:
        save();dish=protocol['case'];ids,groups,y=load_split(ROOT/'source/data/splits/dev.csv');_,_,train=load_split(ROOT/'source/data/splits/train.csv');scale=train.mean(0);i=ids.index(dish)
        assert len(ids)==538 and len(set(groups))==182
        record=next(r for r in json.loads((INPUT/'crop_metadata.json').read_text())['records'] if r['dish_id']==dish);box=record['box_xyxy']
        image_path=INPUT/'images'/dish/'rgb.png';assert sha(image_path)==record['image_sha256']=='90bd748e0f74bdd2db1c6007c089a60dd9d2143f75d02b29a189991a8354403e'
        with Image.open(image_path) as im:original=im.convert('RGB')
        with Image.open(INPUT/'crops'/dish/'crop_rgb.png') as im:crop=im.convert('RGB')
        np.testing.assert_array_equal(np.asarray(original.crop(box)),np.asarray(crop))
        neighbor=protocol['neighbor_roi_xyxy'];sham=protocol['equal_area_sham_roi_xyxy']
        def area(b):return (b[2]-b[0])*(b[3]-b[1])
        assert area(neighbor)==area(sham)==24300
        for b in (neighbor,sham):assert box[0]<=b[0]<b[2]<=box[2] and box[1]<=b[1]<b[3]<=box[3]
        weights=BASE/'clip-cache/ViT-B-16.pt';assert sha(weights)=='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
        provenance={'script_sha256':sha(__file__),'protocol_sha256':sha(ROOT/'neighbor-protocol.json'),'protocol':protocol,
            'image_sha256':sha(image_path),'crop_sha256':record['crop_sha256'],'official_weights_sha256':sha(weights),
            'checkpoint_sha256':{str(s):sha(BASE/f'run/results/B11/checkpoints/seed{s}.pt') for s in (0,1,2)},
            'input_food_rois_manually_checked_before_inference':True,'roi_ground_truth_labels_used':False,'labels_used_only_for_posthoc_evaluation':True,
            'limitation':'Single dev-selected case; manually selected image-only ROIs; not an automatic method, not a new generalization score. Sham controls some occlusion effects but cannot isolate all context/appearance changes.'}
        (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
        interventions=[]
        for fill in protocol['fills']:
            fillname='_'.join(map(str,fill))
            for mode in ['neighbor_crop_only','neighbor_original_only','neighbor_both','sham_both']:
                b=sham if mode=='sham_both' else neighbor
                a=np.array(original);a[b[1]:b[3],b[0]:b[2]]=np.array(fill,np.uint8);edited=Image.fromarray(a)
                o=edited if mode in ['neighbor_original_only','neighbor_both','sham_both'] else original
                c=edited.crop(box) if mode in ['neighbor_crop_only','neighbor_both','sham_both'] else crop
                prefix=out/'interventions'/f'{fillname}-{mode}';o.save(str(prefix)+'-original.png');c.save(str(prefix)+'-crop.png')
                interventions.append((fillname,mode,o,c))
        rows=[];reload_checks={}
        for seed in (0,1,2):
            status['stage']=f'baseline_reload_seed{seed}';save();print(status['stage'],flush=True)
            clip,_,preprocess=open_clip.create_model_and_transforms('ViT-B-16',pretrained='openai',cache_dir=str(BASE/'clip-cache'))
            z=np.zeros(512,np.float32);o=np.ones(512,np.float32);model=B11Model(clip.visual,z,o,z,o)
            checkpoint=torch.load(BASE/f'run/results/B11/checkpoints/seed{seed}.pt',map_location='cpu',weights_only=False)
            assert checkpoint['condition']=='B11' and checkpoint['seed']==seed
            state=model.state_dict();state.update(checkpoint['non_visual_state']);state.update({'visual.'+k:v for k,v in checkpoint['selected_visual_state'].items()});model.load_state_dict(state,strict=True);model.cuda().eval()
            target_scale=checkpoint['target_scale'].to('cuda')
            dataset=PairedImages(ids,np.zeros((538,5),np.float32),INPUT,preprocess);loader=DataLoader(dataset,batch_size=16,num_workers=2,pin_memory=True,persistent_workers=True)
            baseline=predict(model,loader,'cuda',target_scale,True)
            with (BASE/f'run/results/B11/dev_predictions_seed{seed}.csv').open() as f:retained=list(csv.DictReader(f))
            assert [r['dish_id'] for r in retained]==ids
            expected=np.array([[float(r['pred_'+t]) for t in TARGETS] for r in retained]);difference=float(np.abs(baseline-expected).max())
            np.testing.assert_allclose(baseline,expected,atol=.001,rtol=1e-5)
            reload_checks[str(seed)]={'n_dev_reproduced':538,'max_absolute_difference_from_rounded_csv':difference,'passed':True}
            bscore=normalized_nutrient_mae(y[i:i+1],baseline[i:i+1],scale)
            def row(fill,mode,values):
                score=normalized_nutrient_mae(y[i:i+1],values[None,:],scale)
                r={'seed':seed,'dish_id':dish,'fill':fill,'variant':mode,'normalized_nutrient_error':float(score),'delta_error_vs_unchanged':float(score-bscore)}
                for j,t in enumerate(TARGETS):r['true_'+t]=float(y[i,j]);r['pred_'+t]=float(values[j]);r['delta_pred_'+t]=float(values[j]-baseline[i,j])
                return r
            rows.append(row('none','baseline',baseline[i]))
            status['stage']=f'interventions_seed{seed}';save()
            with torch.inference_mode():
                for fillname,mode,orig,c in interventions:
                    # Repeat to B11's native prediction batch shape, avoiding a
                    # batch-size numerical change as the intervention.
                    ot=preprocess(pad_to_square(orig)).unsqueeze(0).repeat(16,1,1,1).cuda()
                    ct=preprocess(pad_to_square(c)).unsqueeze(0).repeat(16,1,1,1).cuda()
                    with torch.autocast(device_type='cuda',dtype=torch.float16):v=model(ot,ct,True)
                    values=(v.float()*target_scale)[0].cpu().numpy();assert np.isfinite(values).all() and (values>=0).all()
                    rows.append(row(fillname,mode,values))
            del model,clip,loader,dataset,checkpoint,state;torch.cuda.empty_cache()
        with (out/'predictions.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        means=[]
        keys=[('none','baseline')]+[(('_'.join(map(str,fill))),m) for fill in protocol['fills'] for m in ['neighbor_crop_only','neighbor_original_only','neighbor_both','sham_both']]
        for fill,mode in keys:
            rr=[r for r in rows if r['fill']==fill and r['variant']==mode];assert len(rr)==3
            means.append({'fill':fill,'variant':mode,'seeds':3,**{k:float(np.mean([r[k] for r in rr])) for k in rows[0] if k not in ['seed','dish_id','fill','variant']}})
        result={'status':'completed','dish_id':dish,'plate_group':groups[i],'native_baseline_reload_checks':reload_checks,'mean_across_seeds':means,
            'interpretation':'A diagnostic input intervention on one selected dev failure, not a learned automatic preprocessing method or evidence of population-level improvement.',
            'final_test_accessed':False,'training_performed':False,'github_publication_performed':False}
        (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');status.update(stage='finished',elapsed_seconds=time.time()-start);save();print(json.dumps(result,indent=2),flush=True)
    except BaseException as error:status.update(stage_failed=status['stage'],stage='failed',error=repr(error),elapsed_seconds=time.time()-start);save();raise
if __name__=='__main__':main()
