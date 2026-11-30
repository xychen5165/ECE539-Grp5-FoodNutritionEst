"""Server-only descriptive error analysis; no fitting, inference or test access."""
from pathlib import Path
import csv, hashlib, json, math, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/home/yuyf/cs539/b11-clip-vitb16-20261129')
SOURCE=ROOT/'source'; INPUT=Path('/home/yuyf/cs539/b6-inputs')
OUT=ROOT/'error-analysis-20261129';OUT.mkdir(exist_ok=True)
PARTA=Path('/home/yuyf/cs539/sam_prompt_free_20261120/A_food_segmentation/debug_validation')
sys.path.insert(0,str(SOURCE))
from src.evaluate import TARGETS,load_split,normalized_nutrient_mae

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def write(name,rows):
    if not rows:return
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ranks(x):
    x=np.asarray(x);u,inv,count=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(count)-(count-1)/2)[inv]
def corr(a,b):
    if len(a)<3 or np.std(a)==0 or np.std(b)==0:return None
    return float(np.corrcoef(ranks(a),ranks(b))[0,1])
def group_profile(label,membership):
    rows=[]
    for name,ix in membership:
        ix=np.asarray(ix,dtype=bool)
        if not ix.any():continue
        row={'stratum':label,'bin':name,'n_dishes':int(ix.sum()),'n_plate_groups':len(set(np.array(groups)[ix])),
             'B11_normalized_nutrient_mae':float(score[ix].mean()),'B6_normalized_nutrient_mae':float(oldscore[ix].mean()),
             'delta_B11_minus_B6':float((score-oldscore)[ix].mean()),'mean_true_mass_g':float(y[ix,0].mean()),
             'mean_predicted_mass_g_across_seeds':float(pred[:,ix,0].mean()),
             'mean_true_energy_kcal':float(y[ix,1].mean()),'mean_predicted_energy_kcal_across_seeds':float(pred[:,ix,1].mean()),
             'mass_bias_g':float((pred[:,ix,0]-y[ix,0]).mean()),'energy_bias_kcal':float((pred[:,ix,1]-y[ix,1]).mean())}
        for j,t in enumerate(TARGETS):
            row['MAE_'+t]=float(ae[:,ix,j].mean())
            row['mean_true_'+t]=float(y[ix,j].mean())
            row['mean_predicted_'+t]=float(pred[:,ix,j].mean())
            row['bias_'+t]=float((pred[:,ix,j]-y[ix,j]).mean())
        rows.append(row)
    return rows

assert not subprocess.check_output(['git','status','--porcelain'],cwd=SOURCE,text=True).strip()
assert not subprocess.check_output(['git','remote'],cwd=SOURCE,text=True).strip()
before_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()
train_ids,train_groups,train=load_split(SOURCE/'data/splits/train.csv')
ids,groups,y=load_split(SOURCE/'data/splits/dev.csv');scale=train.mean(0)
assert len(ids)==538 and len(set(groups))==182 and len(train_ids)==2135
assert not set(groups)&set(train_groups)
records=read(SOURCE/'data/splits/dev.csv');meta={r['dish_id']:r for r in records}
folders={'B11':ROOT/'run/results/B11','B6':Path('/home/yuyf/cs539/b6-run-20261122/results/B6')}
allpred={}
for model,folder in folders.items():
    values=[]
    for seed in (0,1,2):
        rows=read(folder/f'dev_predictions_seed{seed}.csv')
        assert [r['dish_id'] for r in rows]==ids and [r['plate_group'] for r in rows]==groups
        truth=np.array([[float(r['true_'+t]) for t in TARGETS] for r in rows]);np.testing.assert_allclose(truth,y,rtol=0,atol=.00051)
        p=np.array([[float(r['pred_'+t]) for t in TARGETS] for r in rows]);assert np.isfinite(p).all() and (p>=0).all();values.append(p)
    allpred[model]=np.stack(values)
pred=allpred['B11'];old=allpred['B6'];ae=np.abs(pred-y);oldae=np.abs(old-y)
score=(ae[:,:,1:]/scale[1:]).mean(axis=(0,2));oldscore=(oldae[:,:,1:]/scale[1:]).mean(axis=(0,2))
meanpred=pred.mean(0);bias=pred-y
for name,p in allpred.items():
    expected=json.loads((folders[name]/'metrics.json').read_text())['summary']['normalized_nutrient_mae_mean']
    actual=np.mean([normalized_nutrient_mae(y,z,scale) for z in p]);assert abs(expected-actual)<1e-4
crop={r['dish_id']:r for r in json.loads((INPUT/'crop_metadata.json').read_text())['records']}
perdish=[]
for i,dish in enumerate(ids):
    c=crop[dish]
    with Image.open(INPUT/'images'/dish/'rgb.png') as im:w,h=im.size
    box=c['box_xyxy'];assert 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h
    r={'dish_id':dish,'plate_group':groups[i],'n_ingredients':int(meta[dish]['n_ingredients']),
       'energy_mismatch_flag':int(meta[dish]['energy_mismatch_flag']),'deprecated_ingredient_flag':int(meta[dish]['deprecated_ingredient_flag']),
       'B11_normalized_error_mean_across_seeds':float(score[i]),'B6_normalized_error_mean_across_seeds':float(oldscore[i]),
       'delta_B11_minus_B6':float(score[i]-oldscore[i]),'crop_bbox_area_fraction':(box[2]-box[0])*(box[3]-box[1])/(w*h),
       'image_width':w,'image_height':h,'crop_box_xyxy':json.dumps(box)}
    for j,t in enumerate(TARGETS):
        r['true_'+t]=float(y[i,j]);r['pred_mean_'+t]=float(meanpred[i,j]);r['pred_seed_std_'+t]=float(pred[:,i,j].std(ddof=1))
        r['B11_mean_absolute_error_'+t]=float(ae[:,i,j].mean())
        for s in (0,1,2):r[f'pred_seed{s}_{t}']=float(pred[s,i,j])
    perdish.append(r)
write('per_dish_errors.csv',perdish)
order=np.argsort(-score,kind='stable');delta=score-oldscore
write('worst_30_dishes.csv',[perdish[i] for i in order[:30]])
write('regressions_vs_B6.csv',[perdish[i] for i in np.argsort(-delta)[:30]])
write('improvements_vs_B6.csv',[perdish[i] for i in np.argsort(delta)[:30]])
profiles=[]
for j,name in [(0,'true_mass_training_quartiles'),(1,'true_energy_training_quartiles')]:
    q=np.quantile(train[:,j],[.25,.5,.75]);idx=np.digitize(y[:,j],q,right=True)
    profiles+=group_profile(name,[(f'Q{k+1}',idx==k) for k in range(4)])
    write(name+'_cutoffs.csv',[{'q25':q[0],'q50':q[1],'q75':q[2]}])
ni=np.array([r['n_ingredients'] for r in perdish])
profiles+=group_profile('ingredient_count',[('1',ni==1),('2-3',(ni>=2)&(ni<=3)),('4-6',(ni>=4)&(ni<=6)),('7+',ni>=7)])
for flag in ('energy_mismatch_flag','deprecated_ingredient_flag'):
    x=np.array([r[flag] for r in perdish]);profiles+=group_profile(flag,[(str(k),x==k) for k in (0,1)])
for j,t in enumerate(TARGETS[1:],1):
    q10,q90=np.quantile(train[:,j],[.1,.9]);profiles+=group_profile('true_'+t+'_train_tails',[('bottom10',y[:,j]<=q10),('middle80',(y[:,j]>q10)&(y[:,j]<q90)),('top10',y[:,j]>=q90)])
write('stratified_errors.csv',profiles)
target_metrics=[]
for j,t in enumerate(TARGETS):
    e=ae[:,:,j];signed=bias[:,:,j]
    target_metrics.append({'target':t,'train_mean':float(scale[j]),'dev_mean':float(y[:,j].mean()),'B6_MAE':float(oldae[:,:,j].mean()),
       'B11_MAE':float(e.mean()),'B11_normalized_MAE':float(e.mean()/scale[j]),'B11_RMSE':float(np.sqrt((signed**2).mean())),
       'mean_signed_error':float(signed.mean()),'median_absolute_error_seed_dish':float(np.median(e)),
       'p90_absolute_error_seed_dish':float(np.quantile(e,.9)),'fraction_overpredicted_seed_dish':float((signed>0).mean()),
       'true_pred_spearman_mean_prediction':corr(y[:,j],meanpred[:,j]),'pred_to_true_deviation_std_ratio':float(meanpred[:,j].std()/y[:,j].std())})
write('target_metrics.csv',target_metrics)
outliers=[]
for frac in (.01,.05,.1,.2):
    n=int(math.ceil(len(ids)*frac));top=order[:n]
    outliers.append({'fraction_requested':frac,'n_dishes':n,'n_groups':len({groups[i] for i in top}),'share_total_error':float(score[top].sum()/score.sum()),
       'top_mean_error':float(score[top].mean()),'remaining_mean_error':float(score[order[n:]].mean())})
write('error_concentration.csv',outliers)
plate=[]
for g in sorted(set(groups)):
    ii=np.array(groups)==g
    plate.append({'plate_group':g,'n_dishes':int(ii.sum()),'mean_B11_error':float(score[ii].mean()),'sum_B11_error':float(score[ii].sum()),'mean_delta_vs_B6':float(delta[ii].mean())})
write('plate_group_errors.csv',sorted(plate,key=lambda r:-r['mean_B11_error']))
# A label-assisted diagnostic only, never a model score or deployable correction.
oracle=pred.copy();oracle[:,:,1:]*=(y[None,:,0]/np.maximum(pred[:,:,0],1e-6))[:,:,None]
oracle_scores=[normalized_nutrient_mae(y,z,scale) for z in oracle]
mass_diagnostic={'uses_ground_truth_mass':True,'deployable_result':False,'purpose':'Descriptive oracle mass rescaling of retained nutrient predictions, not retraining or a causal attribution',
    'B11_raw_mean_score':float(score.mean()),'oracle_mass_rescaled_score_mean':float(np.mean(oracle_scores)),
    'oracle_scores_per_seed':list(map(float,oracle_scores)),
    'mass_absolute_error_vs_nutrient_error_spearman':corr(ae[:,:,0].mean(0),score),
    'true_mass_vs_nutrient_error_spearman':corr(y[:,0],score),
    'true_energy_vs_nutrient_error_spearman':corr(y[:,1],score),
    'ingredient_count_vs_nutrient_error_spearman':corr(ni,score),
    'seed_prediction_disagreement_vs_error_spearman':corr((pred[:,:,1:].std(0)/scale[1:]).mean(1),score)}

# Only open the 103 whitelisted dev annotation masks. Require exact predicted-mask
# SHA match to the crop handoff before associating its metrics with B11.
ann_rows=read(PARTA/'annotation_protocol/dev_tuning.csv');assert len(ann_rows)==103
previous={r['dish_id']:r for r in read(PARTA/'outputs/prompt_free_sam_v1/finetuned_dev_metrics.csv')}
idx={d:i for i,d in enumerate(ids)};annotations=[];mask_sha_matched=0
for a in ann_rows:
    dish=a['dish_id'];assert a['project_split']=='dev' and dish in idx and groups[idx[dish]]==a['plate_group']
    f=PARTA/'outputs/prompt_free_sam_v1/finetuned'/dish/'mask.png'
    matched=sha(f)==crop[dish]['mask_sha256']
    mask_sha_matched+=int(matched)
    predmask=np.asarray(Image.open(f))>0
    gtpath=PARTA/'local_data/hand_nutrition5k_0997586'/a['annotation_mask']
    labels=np.asarray(Image.open(gtpath));assert labels.ndim==2 and labels.shape==predmask.shape
    gt=labels>0;assert gt.any()
    tp=int((predmask&gt).sum());fp=int((predmask&~gt).sum());fn=int((~predmask&gt).sum())
    iou=tp/(tp+fp+fn);recall=tp/(tp+fn);precision=tp/(tp+fp) if tp+fp else 0
    np.testing.assert_allclose([iou,recall,precision],[float(previous[dish][k]) for k in ['iou','recall','precision']],atol=1e-12,rtol=0)
    x1,y1,x2,y2=crop[dish]['box_xyxy'];coverage=float(gt[y1:y2,x1:x2].sum()/gt.sum())
    rating='pass' if iou>=.85 and recall>=.9 and precision>=.9 else ('fail' if iou<.5 else 'partial')
    annotations.append({'dish_id':dish,'plate_group':a['plate_group'],'predicted_mask_matches_handoff':matched,
       'iou':iou if matched else None,'precision':precision if matched else None,'recall':recall if matched else None,'rating':rating if matched else 'unverified_version',
       'crop_bbox_ground_truth_food_coverage':coverage,'B11_nutrient_error':float(score[idx[dish]]),'B6_nutrient_error':float(oldscore[idx[dish]]),
       'predicted_mask_sha256':sha(f),'annotation_mask_sha256':sha(gtpath)})
write('annotated_dev_segmentation_join.csv',annotations)
matched_annotations=[r for r in annotations if r['predicted_mask_matches_handoff']]
ann_summary={'n_whitelisted_dev':103,'n_exact_crop_mask_sha_matches':mask_sha_matched,
    'n_plate_groups':len({r['plate_group'] for r in annotations}),
    'not_independent_segmentation_test':'This dev subset previously selected the segmentation checkpoint; descriptive analysis only',
    'iou_vs_nutrient_error_spearman_matched_subset_only':corr([r['iou'] for r in matched_annotations],[r['B11_nutrient_error'] for r in matched_annotations]),
    'selection_warning':'Only exact-hash matched masks can be joined; all matched cases pass, so no pass/fail causal comparison is available. Hash mismatch does not by itself prove pixel differences.',
    'mean_crop_bbox_food_coverage':float(np.mean([r['crop_bbox_ground_truth_food_coverage'] for r in annotations])),
    'n_crop_bbox_food_coverage_below_99pct':sum(r['crop_bbox_ground_truth_food_coverage']<.99 for r in annotations),
    'n_crop_bbox_food_coverage_below_95pct':sum(r['crop_bbox_ground_truth_food_coverage']<.95 for r in annotations),'by_rating':{}}
for name in ['pass','partial','fail']:
    rr=[r for r in annotations if r['rating']==name]
    ann_summary['by_rating'][name]={'n':len(rr),'n_groups':len({r['plate_group'] for r in rr}),
        'mean_B11_error':float(np.mean([r['B11_nutrient_error'] for r in rr])) if rr else None,
        'mean_IoU':float(np.mean([r['iou'] for r in rr])) if rr else None}

# Deliberately select different plate groups for review, not repeated photos.
selected=[];used=set()
for label,ranking,count in [('worst',order,12),('regression',np.argsort(-delta),4),('improvement',np.argsort(delta),4)]:
    n=0
    for i in ranking:
        if groups[i] in used or (label=='regression' and delta[i]<=0) or (label=='improvement' and delta[i]>=0):continue
        used.add(groups[i]);selected.append({'selection':label,**perdish[i]});n+=1
        if n==count:break
write('visual_review_cases.csv',selected)
fontpath='/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf'
try:font=ImageFont.truetype(fontpath,19)
except OSError:font=ImageFont.load_default()
for page in range(math.ceil(len(selected)/4)):
    canvas=Image.new('RGB',(1300,4*330),'white');draw=ImageDraw.Draw(canvas)
    for row,r in enumerate(selected[page*4:page*4+4]):
        dish=r['dish_id'];top=row*330
        caption=f"{r['selection']} | {dish} | {r['plate_group']} | n_ing={r['n_ingredients']} | B11 {r['B11_normalized_error_mean_across_seeds']:.3f}, B6 {r['B6_normalized_error_mean_across_seeds']:.3f}"
        draw.text((12,top+3),caption,font=font,fill='black')
        draw.text((12,top+28),f"Mass true/pred: {r['true_mass_g']:.0f}/{r['pred_mean_mass_g']:.0f} g; Energy true/pred: {r['true_energy_kcal']:.0f}/{r['pred_mean_energy_kcal']:.0f} kcal. Predictions shown: seed mean.",font=font,fill='black')
        for col,(folder,name) in enumerate([('images','rgb.png'),('crops','crop_rgb.png')]):
            with Image.open(INPUT/folder/dish/name) as im:
                im=im.convert('RGB')
                if col==0:ImageDraw.Draw(im).rectangle(crop[dish]['box_xyxy'],outline=(255,40,40),width=3)
                im.thumbnail((630,265));canvas.paste(im,(10+650*col+(630-im.width)//2,top+60+(265-im.height)//2))
    canvas.save(OUT/f'visual-review-{page+1}.png')

fig,axes=plt.subplots(2,3,figsize=(14,8))
for j,ax in enumerate(axes.flat[:5]):
    ax.scatter(y[:,j],meanpred[:,j],s=12,alpha=.45)
    hi=max(y[:,j].max(),meanpred[:,j].max())*1.03;ax.plot([0,hi],[0,hi],color='black',ls='--',lw=1)
    ax.set(xlabel='True',ylabel='Prediction (seed mean)',title=TARGETS[j]);ax.grid(alpha=.15)
ax=axes.flat[5];ax.scatter(y[:,0],score,s=12,alpha=.45);ax.set(xlabel='True mass (g)',ylabel='Mean per-dish normalized error',title='Error vs portion size');ax.grid(alpha=.15)
fig.suptitle('B11 descriptive development error analysis (538 dishes; no test data)');fig.tight_layout();fig.savefig(OUT/'prediction-diagnostics.png',dpi=150);plt.close(fig)

stats={'status':'completed','n_dev_dishes':538,'n_dev_plate_groups':182,'train_target_means':dict(zip(TARGETS,map(float,scale))),
    'headline_score_definition':'Mean absolute nutrient error across seeds, dishes and four nutrients, divided by training target means. Mass excluded. Ranking aggregates absolute errors, not ensemble errors.',
    'B11_raw_score_mean_across_seeds':float(score.mean()),'B6_raw_score_mean_across_seeds':float(oldscore.mean()),
    'n_dishes_improved_vs_B6':int((delta<0).sum()),'n_dishes_worsened_vs_B6':int((delta>0).sum()),
    'target_metrics':target_metrics,'strata':profiles,'error_concentration':outliers,'mass_diagnostic':mass_diagnostic,
    'annotated_dev_segmentation':ann_summary,'top_worst_dish_ids':[ids[i] for i in order[:12]],
    'visual_review_pending':True,'limitations':['Descriptive dev analysis, repeated samples within plate groups are correlated',
      'No causal original-only/crop-only control exists for B11; crop bbox coverage is not mask IoU',
      'Oracle mass rescaling reads dev truth for diagnosis only; never a deployable result or reported model improvement',
      'Segmentation annotated dev subset was used for selecting the SAM checkpoint; not an independent segmentation test'],
    'final_test_accessed':False,'training_or_new_inference_performed':False,'github_publication_performed':False}
(OUT/'analysis.json').write_text(json.dumps(stats,indent=2)+'\n')
manifest={'execution_source_commit':before_commit,'script_sha256':sha(__file__),
    'input_sha256':{str(p):sha(p) for p in [SOURCE/'data/splits/train.csv',SOURCE/'data/splits/dev.csv',INPUT/'crop_metadata.json',
       PARTA/'annotation_protocol/dev_tuning.csv',PARTA/'outputs/prompt_free_sam_v1/finetuned_dev_metrics.csv',
       *[f/f'dev_predictions_seed{s}.csv' for f in folders.values() for s in (0,1,2)]]},
    'source_clean_after':not subprocess.check_output(['git','status','--porcelain'],cwd=SOURCE,text=True).strip(),
    'source_commit_unchanged':subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()==before_commit,
    'final_test_accessed':False}
assert manifest['source_clean_after'] and manifest['source_commit_unchanged']
(OUT/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:v for k,v in stats.items() if k not in ['strata','target_metrics']},indent=2))
