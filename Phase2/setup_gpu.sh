#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,11), "Use Python 3.10 or 3.11 for Leaspy compatibility"'
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
# CUDA 12.1 for compatible RTX 20/30/40 GPUs; override for newer hardware.
python -m pip install "torch==${TORCH_VERSION:-2.4.1}" --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
# The released Leaspy fork imports matplotlib.cm.get_cmap (removed in new releases).
python -m pip install 'numpy==1.26.4' 'matplotlib==3.8.4' 'nibabel==5.3.2' 'scikit-image==0.25.2' -e ..
python -c 'import torch,brlp,leaspy,nibabel; assert torch.cuda.is_available(), "CUDA not available"; print(torch.__version__, torch.cuda.get_device_name(0))'
python -m pip freeze > .venv/requirements-resolved.txt
