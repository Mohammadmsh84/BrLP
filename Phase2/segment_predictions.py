#!/usr/bin/env python3
"""Produce independent SynthSeg 2.0 segmentations of the generated MRIs."""
from pathlib import Path
import argparse, shutil, subprocess

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--executable',default='mri_synthseg');p.add_argument('--gpu',action='store_true');p.add_argument('--docker-image',default='lemuelpuglisi/turboprep:latest');a=p.parse_args()
exe=shutil.which(a.executable); docker=shutil.which('docker')
# The original work.zip logs indicate turboprep was run in Docker. Its image
# contains FreeSurfer 7.4.1. Reuse an existing local image if available rather
# than download another large installation. Mount only the prediction folder.
use_docker=False
if not exe and docker:
    probe=subprocess.run([docker,'image','inspect',a.docker_image],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);use_docker=probe.returncode==0
if not exe and not use_docker:raise SystemExit('mri_synthseg not found and the turboprep Docker image is not locally available. Activate FreeSurfer >=7.4 or restore your local turboprep Docker image, then rerun segmentation.')
files=sorted(a.predictions.glob('*/prediction.nii.gz'))
if not files:raise SystemExit('No BrLP predictions found')
for src in files:
    dst=src.parent/'prediction_segm.nii.gz'
    if dst.exists():print(f'Already segmented {src.parent.name}');continue
    if use_docker:
        cmd=[docker,'run','--rm','--entrypoint','/opt/freesurfer-7.4.1/bin/mri_synthseg','-v',f'{src.parent.resolve()}:/data',a.docker_image,'--i','/data/prediction.nii.gz','--o','/data/prediction_segm.nii.gz','--fast','--threads',str(a.threads),'--qc','/data/synthseg_qc.csv','--cpu']
    else:
        cmd=[exe,'--i',str(src.resolve()),'--o',str(dst.resolve()),'--fast','--threads',str(a.threads),'--qc',str((src.parent/'synthseg_qc.csv').resolve())]
        if not a.gpu:cmd.append('--cpu')
    subprocess.run(cmd,check=True)
    if not dst.is_file() or dst.stat().st_size==0:raise RuntimeError(f'SynthSeg returned no output: {dst}')
