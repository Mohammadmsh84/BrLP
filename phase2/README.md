# BrLP phase 2 — reproducible held-out pair evaluation

This folder extends the official BrLP code with a local, repeatable pilot:
one baseline T1-weighted MRI, one strictly held-out follow-up MRI (GT) per
subject. No ADNI scans, subject-specific metadata, weights, or private outputs
are committed. Keep them local; this repository is public.

## Status and scope

The evaluator has been exercised on real longitudinal pairs with the
**persistence control** (baseline unchanged). BrLP inference/SynthSeg are not
yet verified end-to-end. The official weight links are hosted on the author's
university SharePoint, separate from GitHub authorization. A GPU plus authorized
access to all four pretrained assets is needed. A format check is not proof
of successful model loading.

The pretrained CLI supplies DCM; the paper's single-image table uses a Huber LM
auxiliary model. Thus this is a single-baseline DCM pilot, not an exact
reproduction of the 2025 single-image experiment. Use verified covariates if
available; label estimated age and assumed diagnosis explicitly. No GT image
or segmentation is used to condition inference. ADNI was used in the paper's
internal dataset; test membership must be verified before claims of independent
validation.

## Installation (Linux / WSL2, NVIDIA)

Clone this repository, then enter its phase2 directory:

```bash
git clone https://github.com/Mohammadmsh84/BrLP.git
cd BrLP/phase2
nvidia-smi
PYTHON_BIN=python3.11 bash setup_gpu.sh
source .venv/bin/activate
```

Use Python 3.10 or 3.11. The script installs PyTorch 2.4.1 + CUDA 12.1 for a
compatible NVIDIA driver and RTX 20/30/40-series GPU. For newer hardware choose
an official compatible PyTorch build via TORCH_VERSION and TORCH_INDEX_URL
(https://pytorch.org/get-started/locally/). Install FreeSurfer >=7.4 and activate
its environment for mri_synthseg. Alternatively the segmentation helper can use
an existing local turboprep Docker image (fallback not verified here).

## Input, weights and files

Extract the preprocessed dataset so it has `work/processed/<image_uid>/normalized.nii.gz`
and `work/processed/<image_uid>/segm.nii.gz`. Copy the private pairs.csv here,
or copy pairs.example.csv to pairs.csv and replace every example value.
Each row has baseline/target dates, IDs, sex code (1 or 2), age at both visits,
target diagnosis (CN/MCI/AD), and metadata provenance. These clinical values
must not be inferred from GT appearances or chosen to optimize test scores.

```bash
python download_weights.py
```

If official links require sign-in, obtain author-approved file access at
https://github.com/LemuelPuglisi/BrLP#pretrained-models, then place the files as
below. No credentials should be sent to a chatbot or committed. Do not use
untrusted checkpoint substitutes.

```
phase2/
  work/processed/<image_uid>/normalized.nii.gz
  work/processed/<image_uid>/segm.nii.gz
  pairs.csv
  models/autoencoder.pth
  models/latentdiffusion.pth
  models/controlnet.pth
  models/dcm-aux/dcm_nc.json
  models/dcm-aux/dcm_mci.json
  models/dcm-aux/dcm_ad.json
```

The downloader accepts the official DCM zip and extracts only the three named
JSON files. Download status and SHA256 hashes are local. If verified checkpoint
filenames differ, edit confs.example.yaml accordingly.

## Run

```bash
# CPU-only persistence evaluation (requires evaluation dependencies)
python evaluate.py --work work --method persistence --output results/persistence

# Validate paths; does not execute inference.
python run_brlp.py --work work --output results/check --dry-run

# Actual GPU smoke test. Use one sample (uncertainty unavailable for m=1).
M=1 BATCH=1 bash run_all.sh work results/brlp_smoke

# Full paper-like LAS: 64 independent samples, with a conservative GPU batch.
# Optional voxel variance incurs 64 extra VAE decodes for each subject.
M=64 BATCH=1 bash run_all.sh work results/brlp_m64 --voxel-uncertainty
```

For 16 GB VRAM start with batch 1, increase to 2 or 4 only after smoke testing;
the total LAS sample count stays 64. Timing depends strongly on GPU and
segmentation. Use SAVE_GRIDS=1 if aligned NIfTI triplets and error maps are
also desired (extra space); default retains final model MRI, segmentation,
latent draws, uncertainty, visualization panels, scores, provenance and report.
All files stay under results/ and are zipped automatically after successful
inference and evaluation. Both methods evaluate exactly the same pairs.

If SynthSeg fails after inference, do not regenerate existing predictions.
Activate FreeSurfer or restore the existing Docker image and resume:
```bash
python segment_predictions.py --predictions results/brlp_m64/predictions
python evaluate.py --work work --method brlp --predictions results/brlp_m64/predictions --output results/brlp_m64/evaluation
python evaluate.py --work work --method persistence --output results/brlp_m64/persistence
python report.py --evaluation results/brlp_m64/evaluation --persistence results/brlp_m64/persistence --run-config results/brlp_m64/predictions/run_config.json --output results/brlp_m64/report.md
```
Archive results locally after resuming. Never substitute GT segmentation for
prediction segmentation. To resume an individual missing prediction only, use
run_brlp.py --subject with identical configuration; do not mix settings.

## Evaluation

Seven main metrics (paper Section 5.2/Tables 2–3): MSE, 3D SSIM, and MAE of
hippocampus, amygdala, lateral ventricles, thalamus and CSF volumes as a
percentage of total segmented brain volume (percentage-point differences).
The independent evaluator performs common-grid MRI linear and label
nearest-neighbor resampling, per-image foreground P1–P99 intensity
normalization, full-grid MSE and Gaussian SSIM, native-label region volume
measurements, and additional foreground-union MSE/SSIM. Protocol JSON records
the exact choices. Use the same protocol for both methods. This is not a
byte-for-byte replication of an unpublished paper evaluator.

Global LAS uncertainty is the mean elementwise latent sample SD (Eq. 3).
Optional voxel variance is squared deviations of every decoded latent from the
decoded LAS mean divided by m-1 (Eq. 4); the evaluator computes foreground
Spearman correlation versus squared prediction error (Section 5.6.3). No
uncertainty is defined for persistence or LAS m=1. The group's mixed-effects
analyses and clinical-trial estimates are outside this small-pilot scope.

## Storage-conscious scaling

Start with 3 pairs, then 9–12 subjects with verified diagnosis (~equal CN/MCI/AD),
then 15, then 30 if resources permit. Select one high-quality 3D whole-brain
T1 MRI per visit, two visits around 24 months apart, with the same acquisition
protocol/scanner when possible. ADNI3 3T is a pragmatic coherent subset rather
than an exact recreation of every original cohort. Store metadata first,
download only unique required scans, keep raw data securely outside the public
repo, and keep final outputs rather than duplicate aligned image grids.
Use one held-out pair per person; prevent leakage and confirm permitted use.

Sources: [paper](https://arxiv.org/abs/2502.08560v2),
[upstream](https://github.com/LemuelPuglisi/BrLP),
[official pretrained models](https://github.com/LemuelPuglisi/BrLP#pretrained-models),
[SynthSeg](https://surfer.nmr.mgh.harvard.edu/fswiki/SynthSeg).
Upstream code snapshot: 9571d28b4e8657c5b57b4dc52c3672acba5334ba.
