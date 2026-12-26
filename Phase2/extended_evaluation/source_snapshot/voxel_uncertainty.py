"""Decode the saved latent bank, compute raw decoder-space sample variance about D(mean Z).
Compare ranks with squared normalized MRI error, aligned to the predicted image grid.
No diffusion re-sampling. Pilot/full coverage is set by the queue.
"""
import argparse,json,time,tempfile
from pathlib import Path
import numpy as np
import torch,nibabel as nib
from scipy.stats import spearmanr
from nibabel.processing import resample_from_to
from brlp import const,networks,utils
from lm_common import check,digest,dump,read_csv

def norm(x):
    x=np.asarray(x,dtype=np.float32)
    lo,hi=np.percentile(x,[5,99.5])
    x=np.clip(x,lo,hi)
    return (x-x.min())/max(float(np.ptp(x)),1e-8)
@torch.no_grad()
def run(a):
    config=json.loads((a.run/"run_config.json").read_text())
    check(config["m"]==64 and config["weights_sha"]["autoencoder"]==digest(a.weight),"Unexpected bank/checkpoint")
    check(config["visits_sha"]==digest(a.work/"visits.csv"),"Dataset mismatch")
    rows=read_csv(a.run/"test_manifest.csv")[:a.limit]
    a.out.mkdir(exist_ok=True,parents=True)
    spec=dict(parent=digest(a.run/"run_config.json"),script=digest(__file__),n=len(rows))
    man=a.out/"config.json"
    if man.exists():check(json.loads(man.read_text())==spec,"Voxel resume mismatch")
    else:dump(man,spec)
    ae=networks.init_autoencoder(str(a.weight)).to("cuda").eval()
    def decode(z):
        x=ae.decode_stage_2_outputs(utils.to_vae_latent_trick(torch.from_numpy(z).float()).unsqueeze(0).to("cuda"))
        return utils.to_mni_space_1p5mm_trick(x.squeeze(0).cpu()).squeeze(0).numpy().astype("float32")
    for i,r in enumerate(rows,1):
        tic=time.monotonic()
        parent=a.run/"predictions"/r["subject_id"]/r["target_uid"]
        done=json.loads((parent/"complete.json").read_text())
        check(all(digest(parent/f)==v for f,v in done["sha256"].items()),"Invalid parent")
        dest=a.out/r["target_uid"]
        if dest.exists():
            rec=json.loads((dest/"result.json").read_text())
            check(rec["parent"]==digest(parent/"complete.json") and all(digest(dest/f)==v for f,v in rec["sha256"].items()),"Voxel resume mismatch")
            print("VOXEL_SKIP",i,len(rows),flush=True);continue
        with np.load(parent/"las_latents.npz") as f:z=f["latents"]
        check(len(z)==64 and np.isfinite(z).all(),"Incomplete bank")
        mean=decode(z.mean(axis=0))
        var=np.zeros_like(mean,dtype=np.float64)
        for k,latent in enumerate(z,1):
            delta=decode(latent)-mean
            var+=delta.astype(np.float64)**2
            if k%4==0:print("VOXEL_DECODE",i,len(rows),k,64,flush=True)
        var=(var/63).astype("float32")
        pred=nib.load(parent/"prediction.nii.gz")
        gt=nib.load(a.work/"processed"/r["target_uid"]/"normalized.nii.gz")
        truth=norm(resample_from_to(gt,pred).get_fdata(dtype=np.float32))
        img=norm(pred.get_fdata(dtype=np.float32))
        # Raw decoded variance (not averaged intensities) vs normalized evaluation error.
        error=(img-truth)**2
        mask=resample_from_to(nib.load(a.work/"processed"/r["baseline_uid"]/"segm.nii.gz"),pred,order=0).get_fdata()>0
        check(var.shape==error.shape and mask.any() and np.isfinite(var).all(),"Volume mismatch")
        rho=float(spearmanr(var[mask],error[mask]).statistic)
        d=Path(tempfile.mkdtemp(prefix=".voxel-partial-",dir=a.out))
        for name,arr in (("raw_variance",var),("normalized_error",error)):
            nib.save(nib.Nifti1Image(arr,pred.affine),d/(name+".nii.gz"))
        dump(d/"result.json",dict(subject=r["subject_id"],target=r["target_uid"],months=r["months"],spearman_rho=rho if np.isfinite(rho) else None,n_voxels=int(mask.sum()),seconds=time.monotonic()-tic,parent=digest(parent/"complete.json"),sha256={p.name:digest(p) for p in d.iterdir()}))
        d.rename(dest)
        print("VOXEL_DONE",i,len(rows),round(time.monotonic()-tic,2),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("run","work","weight","out"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--limit",required=True,type=int)
    run(p.parse_args())
