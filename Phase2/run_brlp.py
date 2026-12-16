#!/usr/bin/env python3
"""BrLP inference using upstream model architecture, DCM and DDIM schedule.
Changes versus upstream CLI: predict only target age (float), LAS samples in
memory-bounded batches, save global uncertainty and optional voxel map. GT scans
and their segmentations are never read by this program.
"""
from pathlib import Path
import argparse, csv, hashlib, json, math, sys, time

UPSTREAM_COMMIT='9571d28b4e8657c5b57b4dc52c3672acba5334ba'


def pairs_from(path):
    with open(path,newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    if not rows or len(set(r['subject_id'] for r in rows))!=len(rows): raise ValueError('Expected unique subjects in pairs.csv')
    for r in rows:
        sid=r['subject_id'];uid=r['baseline_uid']
        if any(Path(x).name!=x or x in ('','.','..') for x in (sid,uid)):raise ValueError('Invalid subject or image id')
        if r['target_diagnosis'] not in ('CN','MCI','AD'): raise ValueError(f'{sid}: missing or invalid target diagnosis')
        a,b=float(r['baseline_age']),float(r['target_age'])
        if not (math.isfinite(a) and math.isfinite(b) and 0<a<b<120 and int(r['sex']) in (1,2)):raise ValueError(f'{sid}: invalid ages or sex')
        if not r['age_source'] or not r['diagnosis_source']:raise ValueError(f'{sid}: document age and diagnosis provenance')
    return rows


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,required=True);p.add_argument('--pairs',type=Path,default=Path(__file__).with_name('pairs.csv'));p.add_argument('--config',type=Path,default=Path(__file__).with_name('confs.example.yaml'));p.add_argument('--output',type=Path,required=True);p.add_argument('--m',type=int,default=64);p.add_argument('--batch',type=int,default=1);p.add_argument('--ddim-steps',type=int,default=25);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--voxel-uncertainty',action='store_true');p.add_argument('--subject',action='append');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    if a.m<1 or a.batch<1 or not 1<=a.ddim_steps<=1000:p.error('Invalid LAS or DDIM setting')
    rows=pairs_from(a.pairs)
    if a.subject:
        rows=[r for r in rows if r['subject_id'] in a.subject]
        if len(rows)!=len(set(a.subject)):p.error('Unknown subject')
    for r in rows:
        d=a.work/'processed'/r['baseline_uid']
        for name in ('normalized.nii.gz','segm.nii.gz'):
            if not (d/name).is_file():raise FileNotFoundError(d/name)
        print(r['subject_id'], 'source',r['baseline_uid'],'ages',r['baseline_age'],r['target_age'],'diagnosis',r['target_diagnosis'],r['diagnosis_source'])
    import yaml
    confs=yaml.safe_load(a.config.read_text())
    def resolve(x):
        pth=Path(x);return pth if pth.is_absolute() else (a.config.resolve().parent/pth)
    for k in ('autoencoder','unet','controlnet'):confs[k]=str(resolve(confs[k]))
    for k in ('cn','mci','ad'):confs['aux'][k]=str(resolve(confs['aux'][k]))
    required=[confs[k] for k in ('autoencoder','unet','controlnet')]+list(confs['aux'].values())
    missing=[f for f in required if not Path(f).is_file()]
    if missing:
        print('Missing official weights/configuration:\n'+'\n'.join(missing),file=sys.stderr)
        if a.dry_run:return 2
        raise FileNotFoundError('Download official checkpoints before inference.')
    if a.dry_run: print('Data and weight paths exist; dry-run does not execute inference.');return 0
    import numpy as np
    import pandas as pd
    import torch
    import nibabel as nib
    from monai import transforms
    from generative.networks.schedulers import DDIMScheduler
    from brlp import const, networks, utils
    from brlp.cli import _measure_synthseg, _map_to_data, _reverse_and_correct
    from leaspy import Leaspy, AlgorithmSettings
    from tqdm import tqdm
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('No CUDA GPU detected; use CUDA-enabled PyTorch on NVIDIA machine.')
    if any((a.output/r['subject_id']/'prediction.nii.gz').exists() for r in rows):raise FileExistsError('Use a new output directory to avoid accidentally mixing runs.')
    a.output.mkdir(parents=True,exist_ok=True)
    digest={Path(k).name:sha256(k) for k in required}
    info={'upstream_commit':UPSTREAM_COMMIT,'device':a.device,'gpu':torch.cuda.get_device_name(0) if a.device=='cuda' else None,'torch':torch.__version__,'m':a.m,'batch':a.batch,'ddim_steps':a.ddim_steps,'seed':a.seed,'auxiliary':'DCM personalized on baseline only; not LM single-image experiment of 2025 paper','weights_sha256':digest,'pairs':[{'subject_id':r['subject_id'],'baseline_age':r['baseline_age'],'target_age':r['target_age'],'target_diagnosis':r['target_diagnosis'],'age_source':r['age_source'],'diagnosis_source':r['diagnosis_source']} for r in rows]}
    (a.output/'run_config.json').write_text(json.dumps(info,indent=2));
    print('Loading official models ...',flush=True)
    ae=networks.init_autoencoder(confs['autoencoder']).to(a.device).eval(); unet=networks.init_latent_diffusion(confs['unet']).to(a.device).eval();control=networks.init_controlnet(confs['controlnet']).to(a.device).eval()
    aux_models={}
    tr=transforms.Compose([transforms.CopyItemsD(keys={'image_path'},names=['image']),transforms.LoadImageD(image_only=True,keys=['image']),transforms.EnsureChannelFirstD(keys=['image']),transforms.SpacingD(pixdim=const.RESOLUTION,keys=['image']),transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE,mode='minimum',keys=['image']),transforms.ScaleIntensityD(minv=0,maxv=1,keys=['image'])])

    @torch.no_grad()
    def sample_latents(start_z, start_age, context, n):
        # Same DDIM scheduler/controlnet denoising as official sampling.py;
        # returning all final latents enables chunked LAS and uncertainty.
        scheduler=DDIMScheduler(num_train_timesteps=1000,schedule='scaled_linear_beta',beta_start=.0015,beta_end=.0205,clip_sample=False)
        scheduler.set_timesteps(num_inference_steps=a.ddim_steps)
        sz=start_z.unsqueeze(0).to(a.device)
        age_map=torch.tensor([start_age/100],device=a.device).view(1,1,1,1,1).expand(1,1,*sz.shape[-3:])
        cond=torch.cat((sz,age_map),dim=1).repeat(n,1,1,1,1)
        ctx=context.view(1,1,-1).to(a.device).repeat(n,1,1)
        z=torch.randn(n,*sz.shape[1:],device=a.device)
        for t in tqdm(scheduler.timesteps,desc='DDIM',leave=False):
            with torch.cuda.amp.autocast(enabled=a.device=='cuda'):
                ts=torch.as_tensor(t,device=a.device).reshape(1).repeat(n)
                down,mid=control(x=z.float(),timesteps=ts,context=ctx,controlnet_cond=cond.float())
                noise=unet(x=z.float(),timesteps=ts,context=ctx.float(),down_block_additional_residuals=down,mid_block_additional_residual=mid)
                z,_=scheduler.step(noise,t,z)
        return z.float().cpu()

    @torch.no_grad()
    def decode(z):
        unpadded=utils.to_vae_latent_trick(z.cpu())
        v=ae.decode_stage_2_outputs(unpadded.unsqueeze(0).to(a.device))
        vol=utils.to_mni_space_1p5mm_trick(v.squeeze(0).cpu()).squeeze(0).numpy().astype(np.float32)
        if not np.isfinite(vol).all():raise ValueError('Non-finite model prediction')
        return vol

    for r in rows:
        tic=time.monotonic();sid=r['subject_id'];d=a.work/'processed'/r['baseline_uid'];ipath=d/'normalized.nii.gz';spath=d/'segm.nii.gz';out=a.output/sid;out.mkdir(exist_ok=True)
        ba=float(r['baseline_age']);ta=float(r['target_age']);dx={'CN':1,'MCI':2,'AD':3}[r['target_diagnosis']];key={1:'cn',2:'mci',3:'ad'}[dx]
        case_seed=(a.seed+int(hashlib.sha256(sid.encode()).hexdigest()[:8],16))%(2**32);torch.manual_seed(case_seed);np.random.seed(case_seed)
        if key not in aux_models:aux_models[key]=Leaspy.load(confs['aux'][key])
        measurements=_measure_synthseg(str(spath),confs)
        patient=_map_to_data(pd.DataFrame([{'ID':'pt','TIME':ba,**measurements}]))
        personalize=aux_models[key].personalize(patient,AlgorithmSettings('scipy_minimize'))
        est=aux_models[key].estimate({'pt':np.array([ta])},personalize)['pt'];est=_reverse_and_correct(est,confs)
        values=[ta/100,(int(r['sex'])-1)/1,(dx-1)/2]+list(est[0]); context=torch.tensor(values,dtype=torch.float32)
        if not torch.isfinite(context).all():raise ValueError('Non-finite conditioning')
        with torch.no_grad():
            x=tr({'image_path':str(ipath)})['image'].unsqueeze(0).to(a.device)
            z0=ae.encode(x)[0];z0=transforms.DivisiblePad(k=4,mode='constant')(z0.squeeze(0)).float();del x
        chunks=[]
        for i in range(0,a.m,a.batch):
            n=min(a.batch,a.m-i);print(f'{sid}: latent samples {i+1}–{i+n}/{a.m}',flush=True)
            chunks.append(sample_latents(z0,ba,context,n))
        latents=torch.cat(chunks); zmean=latents.mean(0); raw=decode(zmean)
        if a.m>1:
            sd=latents.std(dim=0,unbiased=True);glob=float(sd.mean());
        else: glob=None
        # Match official CLI output intensity clipping and masking; only the
        # baseline segmentation may act as a mask for the generated image.
        mri=nib.Nifti1Image(raw,const.MNI152_1P5MM_AFFINE);mri=utils.percnorm_nifti(mri,5,99.5);mri=utils.apply_mask(mri,nib.load(str(spath)))
        nib.save(nib.Nifti1Image(mri.get_fdata(dtype=np.float32),mri.affine),out/'prediction.nii.gz')
        np.savez_compressed(out/'las_latents.npz',latents=latents.numpy(),mean=zmean.numpy())
        if a.voxel_uncertainty and a.m>1:
            ssd=np.zeros(raw.shape,dtype=np.float64)
            for i,z in enumerate(latents):
                print(f'{sid}: decoding uncertainty {i+1}/{a.m}',flush=True);ssd+=np.square(decode(z).astype(np.float64)-raw)
            nib.save(nib.Nifti1Image((ssd/(a.m-1)).astype(np.float32),const.MNI152_1P5MM_AFFINE),out/'voxel_uncertainty.nii.gz')
        (out/'uncertainty.json').write_text(json.dumps({'global_latent_uncertainty':glob,'m':a.m,'definition':'mean of element-wise sample standard deviation of LAS padded latent samples; null for m=1','voxel_map':a.voxel_uncertainty and a.m>1},indent=2))
        (out/'metadata.json').write_text(json.dumps({'subject_id':sid,'baseline_uid':r['baseline_uid'],'baseline_age':ba,'target_age':ta,'sex':int(r['sex']),'assumed_or_known_target_diagnosis':r['target_diagnosis'],'age_source':r['age_source'],'diagnosis_source':r['diagnosis_source'],'seed':case_seed,'ddim_steps':a.ddim_steps,'m':a.m,'batch':a.batch,'conditioning':dict(zip(const.CONDITIONING_VARIABLES,map(float,values))),'runtime_seconds':time.monotonic()-tic},indent=2))
        print(f'{sid}: saved {out / "prediction.nii.gz"}',flush=True)
    return 0

if __name__=='__main__':sys.exit(main())
