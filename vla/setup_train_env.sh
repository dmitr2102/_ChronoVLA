#!/usr/bin/env bash
# Окружение для обучения: Python 3.12, torch с CUDA 12.8 (нужен для RTX 50), LeRobot с SmolVLA.
set -euo pipefail
source /home/dmitr2102/miniconda3/etc/profile.d/conda.sh
export PYTHONNOUSERSITE=1
unset PYTHONPATH
ROOT=/home/dmitr2102/_ChronoVLA
conda create -y -q -n chronovla-train python=3.12 pip
P=/home/dmitr2102/miniconda3/envs/chronovla-train/bin/python
$P -m pip install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
$P -m pip install -q -e "$ROOT/.ext/lerobot[smolvla]"
$P -m pip list | grep -i -E "^(torch|torchvision|torchcodec|numpy|lerobot|transformers|datasets|gymnasium|accelerate|av|safetensors|huggingface)"
$P -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0)); x = torch.randn(8, 8, device='cuda'); print('gpu op ok', float((x @ x).sum()) is not None)"
