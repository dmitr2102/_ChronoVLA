#!/usr/bin/env bash
# Проверка шага 1б: ./run_eval2.sh <файл.pt> <набор> [доп. аргументы eval2.py]. Очередь: flock logs/.eval.lock ./run_eval2.sh …
set -uo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
ckpt=$1; suite=$2; shift 2
env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore eval2.py --ckpt "$ckpt" --suite "$suite" "$@" 2>&1 \
  | grep -v -i "warn\|Loading\|Reducing\|deprecated"
