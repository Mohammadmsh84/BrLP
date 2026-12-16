# Reproduce the Phase 2 pilot locally

Licensed MRI inputs, subject metadata, author-approved pretrained assets and individual outputs are not included in this public release. Obtain authorized access separately. The original inference and evaluation scripts used on the GPU computer are preserved. The historical project revision was `cfd156f8c98ba26b6eefd334a6137460d19530c3`. The current release adds documentation, aggregate results and a standalone segmentation wrapper.

The repository folder was renamed from lowercase `phase2` to `Phase2` to avoid duplicate case-insensitive paths. Existing local runs and ignored data directories are not automatically moved. Use a fresh clone for a new experiment, or safely migrate local data yourself after verifying backups; do not delete the original private run.

## WSL + GPU environment

Use Python 3.11 (not system Python 3.14) and the existing compatible CUDA driver. For the reported RTX 4060 and driver, use CUDA 11.8 PyTorch 2.4.1. From a fresh clone (or an updated checkout with the capitalized folder):
```bash
cd ~/BrLP/Phase2
TORCH_VERSION=2.4.1 TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118 PYTHON_BIN=python3.11 bash setup_gpu.sh
source .venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()'
```

The version manifests in [environment/](environment/) record the successful environments; the project package and Leaspy are pinned by commit. Resolve the matching Python interpreter/driver and install the matching dependency versions before any fresh inference.

## Input and inference

Unpack the authorized `work.zip` into `work/` (the extracted folder must contain `processed/<image_uid>/normalized.nii.gz` and `segm.nii.gz`). Use the authorized private `pairs.csv` in the project folder. Use [pairs.example.csv](pairs.example.csv) as a schema example only. Replace every synthetic value with authorized study metadata; never infer clinical diagnosis from MRI. Use the [official checkpoint links](https://github.com/LemuelPuglisi/BrLP#pretrained-models) and filenames expected by `confs.example.yaml`. Run-specific SHA256 values are recorded in the local run_config.json. Do not copy model weights or pair manifests to public GitHub.

Required local paths:

```text
Phase2/
  pairs.csv
  work/processed/<image_uid>/normalized.nii.gz
  work/processed/<image_uid>/segm.nii.gz
  models/autoencoder.pth
  models/latentdiffusion.pth
  models/controlnet.pth
  models/dcm-aux/dcm_nc.json
  models/dcm-aux/dcm_mci.json
  models/dcm-aux/dcm_ad.json
```

For authorized downloads, use `python download_weights.py` or the author-provided links when sign-in is required. Do not share login credentials.

```bash
python run_brlp.py --work work --output results/check --dry-run
python -u run_brlp.py --work work --device cuda --m 64 --batch 1 --ddim-steps 25 --seed 42 --voxel-uncertainty --output results/brlp_m64/predictions
```

The run refuses overwriting predictions. Use a fresh output directory for a new experiment. No GT image/segmentation is used in this inference code.

## Independent segmentation

The standalone SynthSeg installation used:
```bash
git clone --depth 1 https://github.com/BBillot/SynthSeg.git ~/SynthSeg
uv python install 3.8
uv venv --python 3.8 --seed ~/SynthSeg/.venv
uv pip install --python ~/SynthSeg/.venv/bin/python -r <(sed 's/^tensorflow-gpu==/tensorflow-cpu==/' ~/SynthSeg/requirements_python3.8.txt)
```
Obtain the official model archive through the project author and extract `synthseg_2.0.h5` and `synthseg_qc_2.0.h5` into `~/SynthSeg/models/`. The initial CPU run failed with `std::bad_alloc` under default WSL memory settings. On the reported 15.6 GiB host, the successful setting was a Windows user-profile .wslconfig with memory=10GB and swap=12GB in the [wsl2] section; shut down WSL after editing and restart. Keep one CPU thread for the 3D segmentation; host capacity and free disk space must be checked for other hardware.

Use the resume-friendly standalone wrapper:

```bash
bash segment_standalone.sh results/brlp_m64/predictions
```

The wrapper uses the actual successful SynthSeg options (`--fast --cpu --threads 1`) and checks that both segmentation and QC files exist. A failed segmentation does not require rerunning diffusion. The previous FreeSurfer/Docker helper remains available as an alternative. The newly added wrapper has been syntax/smoke-tested with a synthetic command stub; it is not a new inference experiment.

## Evaluate and report

```bash
python evaluate.py --work work --method brlp --predictions results/brlp_m64/predictions --output results/brlp_m64/evaluation --save-grids
python evaluate.py --work work --method persistence --output results/brlp_m64/persistence
python report.py --evaluation results/brlp_m64/evaluation --persistence results/brlp_m64/persistence --run-config results/brlp_m64/predictions/run_config.json --output results/brlp_m64/report.md
```

If only a segmentation or evaluation failed, do not repeat diffusion inference. Fix the issue and resume. The original inference/evaluation scripts are preserved; a further environment audit is advisable before a fresh installation. Both the evaluation script and report generator produce private, participant-level artifacts and must be run only in authorized local storage.

For a new end-to-end run after standalone SynthSeg installation:

```bash
SYNTHSEG_BACKEND=standalone M=64 BATCH=1 bash run_all.sh work results/new_brlp_m64 --voxel-uncertainty
```

The local runner uses default seed 42 and 25 DDIM steps. Use a new result directory for fresh inference. Run metric checks without patient data using `python -m unittest discover -s tests -v`. The new `plot_aggregate.py` regenerates both public summary charts from the curated CSVs without accessing raw data.
