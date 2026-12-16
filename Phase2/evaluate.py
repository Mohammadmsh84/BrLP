#!/usr/bin/env python3
"""Evaluate three longitudinal pairs using the seven metrics in BrLP Table 2.

This is an independently specified implementation, since the upstream repo does
not include the paper's evaluation script. The persistence method predicts no
change and uses the existing baseline segmentation. BrLP mode requires actual
MRI and SynthSeg labels generated from that MRI, never the target labels.
"""
from pathlib import Path
import argparse, csv, json, time
import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to
from skimage.metrics import structural_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GRID = ((122,146,122), np.array([[-1.5,0,0,90],[0,1.5,0,-126],[0,0,1.5,-72],[0,0,0,1.]]))
REGIONS = {'hippocampus': (17,53), 'amygdala': (18,54), 'lateral_ventricle': (4,43), 'thalamus': (10,49), 'csf': (24,)}
METRICS = ['mse','ssim'] + ['mae_'+r+'_pctpt' for r in REGIONS]


def load(p):
    p=Path(p)
    if not p.is_file(): raise FileNotFoundError(p)
    img=nib.load(str(p))
    if len(img.shape)!=3 or not np.isfinite(img.affine).all(): raise ValueError(f'Invalid image {p}')
    return img


def array(img):
    a=img.get_fdata(dtype=np.float32)
    if not np.isfinite(a).all(): raise ValueError('Non-finite image or labels')
    return a


def labels(img):
    a=array(img)
    if not np.allclose(a,np.rint(a),atol=1e-4) or np.any(a<0): raise ValueError('Non-integer or negative SynthSeg labels')
    return np.rint(a).astype(np.int16)


def native_volumes(seg):
    a=labels(seg); v=abs(np.linalg.det(seg.affine[:3,:3])); total=int(np.count_nonzero(a>0))
    if not total or not v: raise ValueError('Empty brain segmentation or invalid voxel volume')
    out={}
    for r,codes in REGIONS.items():
        n=int(np.count_nonzero(np.isin(a,codes)))
        out[r]={'mm3': n*v,'percent': 100*n/total}
    return out, total*v


def image_on_grid(image, seg):
    im=array(resample_from_to(image, GRID, order=1, mode='constant', cval=0))
    mask=labels(resample_from_to(seg, GRID, order=0, mode='constant', cval=0))>0
    if not mask.any(): raise ValueError('No brain voxels in common grid')
    # Each scan has its own normalization, as MR intensity is arbitrary. Use
    # segmented brain voxels for robust bounds, then map outside brain to zero.
    lo,hi=np.percentile(im[mask],[1,99]);
    if not hi>lo: raise ValueError('Degenerate intensity bounds')
    out=np.clip((im-lo)/(hi-lo),0,1).astype(np.float32);out[~mask]=0
    return out,mask, [float(lo),float(hi)]


def image_metrics(pred,gt,mask):
    err=np.square(pred-gt); score,ssim_map=structural_similarity(gt,pred,data_range=1.0,win_size=11,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
    return {'mse':float(err.mean()),'ssim':float(score),'mse_brain_union':float(err[mask].mean()),'ssim_brain_union':float(ssim_map[mask].mean())}


def write_panels(subject,baseline,pred,gt,outdir,method):
    fig,axes=plt.subplots(3,4,figsize=(11,8),facecolor='white')
    for i,axis in enumerate(range(3)):
        idx=baseline.shape[axis]//2
        for j,(im,title) in enumerate([(baseline,'Baseline MRI'),(pred,'Persistence prediction' if method=='persistence' else 'BrLP prediction'),(gt,'Real follow-up / GT'),(np.abs(pred-gt),'Absolute error')]):
            sl=np.take(im,idx,axis=axis).T
            axes[i,j].imshow(sl,cmap='magma' if j==3 else 'gray',origin='lower',vmin=0,vmax=1 if j!=3 else .5)
            axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
            if i==0: axes[i,j].set_title(title,fontsize=9)
            if j==0: axes[i,j].set_ylabel(['Sagittal','Coronal','Axial'][i],fontsize=9)
    fig.suptitle(f'{subject} — {method.upper()} vs real follow-up',fontsize=13)
    fig.tight_layout();fig.savefig(outdir/f'{subject}.png',dpi=150,bbox_inches='tight');plt.close(fig)


def read_pairs(path):
    with open(path,newline='',encoding='utf-8-sig') as f: pairs=list(csv.DictReader(f))
    if not pairs or len({r['subject_id'] for r in pairs})!=len(pairs): raise ValueError('Expected one held-out pair per subject')
    for r in pairs:
        if r['baseline_uid']==r['target_uid']: raise ValueError('Baseline and GT must differ')
        if r['baseline_date']>=r['target_date']: raise ValueError('Target must be later')
    return pairs


def source_paths(work,uid):
    p=work/'processed'/uid
    return p/'normalized.nii.gz',p/'segm.nii.gz'


def main():
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--pairs',type=Path,default=Path(__file__).with_name('pairs.csv'));p.add_argument('--method',choices=['persistence','brlp'],required=True);p.add_argument('--predictions',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--save-grids',action='store_true',help='Also save normalized image triplets and absolute error NIfTIs (optional storage).');a=p.parse_args()
    if a.method=='brlp' and a.predictions is None: p.error('--predictions required for BrLP')
    a.output.mkdir(parents=True,exist_ok=True); (a.output/'figures').mkdir(exist_ok=True)
    rows=[]; vols=[]; norm_bounds=[]
    for r in read_pairs(a.pairs):
        subject=r['subject_id']; tic=time.monotonic(); bpath,bsegpath=source_paths(a.work,r['baseline_uid']);gpath,gsegpath=source_paths(a.work,r['target_uid']);
        if a.method=='brlp':
            pp=a.predictions/subject/'prediction.nii.gz'; ps=a.predictions/subject/'prediction_segm.nii.gz'
            if pp.resolve() in (bpath.resolve(),gpath.resolve()) or ps.resolve() in (bsegpath.resolve(),gsegpath.resolve()): raise ValueError('BrLP requires independent predictions and segmentations')
        else: pp,ps=bpath,bsegpath
        b,bseg,g,gseg,pred,pseg=map(load,[bpath,bsegpath,gpath,gsegpath,pp,ps])
        bv,bm,bb=image_on_grid(b,bseg); gv,gm,gb=image_on_grid(g,gseg); pv,pm,pb=image_on_grid(pred,pseg)
        rec={'subject_id':subject,'baseline_uid':r['baseline_uid'],'gt_uid':r['target_uid'],'method':a.method,**image_metrics(pv,gv,gm|pm)}
        gt_v,gt_total=native_volumes(gseg); pred_v,pred_total=native_volumes(pseg)
        for region in REGIONS:
            ma=abs(pred_v[region]['percent']-gt_v[region]['percent']);rec['mae_'+region+'_pctpt']=ma
            vols.append(dict(subject_id=subject,method=a.method,region=region,prediction_mm3=pred_v[region]['mm3'],gt_mm3=gt_v[region]['mm3'],prediction_percent=pred_v[region]['percent'],gt_percent=gt_v[region]['percent'],absolute_error_pctpt=ma,prediction_total_brain_mm3=pred_total,gt_total_brain_mm3=gt_total))
        norm_bounds.append(dict(subject_id=subject,baseline_bounds=bb,gt_bounds=gb,prediction_bounds=pb))
        if a.method=='brlp':
            uncertainty_path=a.predictions/subject/'uncertainty.json'
            if uncertainty_path.exists():
                unc=json.loads(uncertainty_path.read_text()); rec['global_latent_uncertainty']=unc.get('global_latent_uncertainty')
            voxel_path=a.predictions/subject/'voxel_uncertainty.nii.gz'
            if voxel_path.exists():
                from scipy.stats import spearmanr
                u=array(resample_from_to(load(voxel_path),GRID,order=1)); foreground=gm|pm
                corr=spearmanr(u[foreground],np.square(pv-gv)[foreground]).statistic
                rec['spearman_voxel_uncertainty_vs_sq_error']=float(corr)
        rows.append(rec)
        write_panels(subject,bv,pv,gv,a.output/'figures',a.method)
        if a.save_grids:
            d=a.output/'grids'/subject;d.mkdir(parents=True,exist_ok=True)
            for name,img in [('baseline',bv),('prediction',pv),('gt',gv),('absolute_error',np.abs(pv-gv))]:nib.save(nib.Nifti1Image(img,GRID[1]),d/f'{name}.nii.gz')
        print(f'{subject} {a.method}: MSE={rec["mse"]:.6f} SSIM={rec["ssim"]:.6f} ({time.monotonic()-tic:.1f}s)',flush=True)
    df=pd.DataFrame(rows); df.to_csv(a.output/'metrics_per_subject.csv',index=False,float_format='%.9f');pd.DataFrame(vols).to_csv(a.output/'regional_volumes.csv',index=False,float_format='%.9f')
    columns=METRICS+['mse_brain_union','ssim_brain_union']; columns += [x for x in ('global_latent_uncertainty','spearman_voxel_uncertainty_vs_sq_error') if x in df]
    summary=pd.DataFrame([{'method':a.method,'metric':c,'n':df[c].count(),'mean':df[c].mean(),'sample_sd':df[c].std(ddof=1)} for c in columns]);summary.to_csv(a.output/'metrics_summary.csv',index=False,float_format='%.9f')
    import skimage, scipy
    (a.output/'evaluation_protocol.json').write_text(json.dumps({'method':a.method,'n':len(rows),'grid_shape':GRID[0],'grid_affine':GRID[1].tolist(),'resampling':'linear MRI; nearest-neighbor labels','intensity_normalization':'per-image P1-P99 in own SynthSeg brain voxels, clipped to [0,1]; background set to 0','image_metrics':'MSE over full common grid; 3D Gaussian SSIM, win_size=11, sigma=1.5, data_range=1, population covariance; additional foreground-union means','volume_metric':'absolute difference between 100 * region voxel count / all nonzero label voxel count in each native label image; percentage points; bilateral regions summed according to upstream constant map','uncertainty':'if available, Spearman correlation of voxel uncertainty and squared normalized prediction error over union of foreground labels; global latent uncertainty from inference run','summary':'mean and sample SD (ddof=1) across subjects','note':'Independent evaluation convention, not a byte-for-byte reproduction of unpublished paper evaluation code. Persistence is baseline MRI unchanged, never a BrLP output. No significance inference at N=3.','software':{'numpy':np.__version__,'nibabel':nib.__version__,'scipy':scipy.__version__,'skimage':skimage.__version__},'normalization_bounds':norm_bounds},indent=2))
    print(summary.to_string(index=False))

if __name__=='__main__': main()
