#!/usr/bin/env python3
"""Make a PRIVATE paper-style figure from genuine aligned MRI and voxel maps.
Does not generate or infer uncertainty from scalar metrics. Do not publish patient-level data."""
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
for k in ('prediction','truth','variance','error','out'):
    p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args()
pred=nib.as_closest_canonical(nib.load(a.prediction))
truth=resample_from_to(nib.load(a.truth),pred)
maps=[nib.as_closest_canonical(nib.load(k)) for k in (a.variance,a.error)]
for im in maps:
    if im.shape != pred.shape or not np.allclose(im.affine,pred.affine,atol=1e-4):
        raise SystemExit('Variance/error must occupy the prediction grid.')
def norm(im):
    x=im.get_fdata(dtype=np.float32); lo,hi=np.percentile(x,[5,99.5])
    x=np.clip(x,lo,hi); return (x-lo)/max(float(hi-lo),1e-8)
vol=[norm(truth),norm(pred)]+[im.get_fdata(dtype=np.float32) for im in maps]
assert all(x.ndim==3 and np.isfinite(x).all() for x in vol)
assert all((x>=0).all() for x in vol[2:])
fig,ax=plt.subplots(3,4,figsize=(10,8),layout='constrained')
for j,(x,label,cmap) in enumerate(zip(vol,['Ground truth','Prediction','Raw decoded variance','Squared normalized error'],['gray','gray','magma','inferno'])):
    vmax=1 if j<2 else max(float(np.percentile(x[x>0],99)) if (x>0).any() else 0,1e-10)
    for i,axis in enumerate([2,1,0]):
        z=np.take(x,x.shape[axis]//2,axis=axis).T
        im=ax[i,j].imshow(z,origin='lower',cmap=cmap,vmin=0,vmax=vmax)
        ax[i,j].set_xticks([]);ax[i,j].set_yticks([])
        if i==0:ax[i,j].set_title(label,fontsize=10)
        if j==0:ax[i,j].set_ylabel(['Axial','Coronal','Sagittal'][i])
    if j>=2:fig.colorbar(im,ax=ax[:,j],shrink=.55,label='Raw variance' if j==2 else 'Squared error')
fig.suptitle('Private research figure • real aligned MRI and saved voxel maps',fontsize=12)
a.out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(a.out,dpi=220,bbox_inches='tight')
print(a.out)
