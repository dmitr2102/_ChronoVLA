#!/usr/bin/env bash
# Проверка этапа 2 (шаг 2а): ./run_eval3.sh <файл.pt> <набор> [доп. аргументы eval3.py]. Очередь: flock logs/.eval.lock ./run_eval3.sh …
set -uo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
ckpt=$1; suite=$2; shift 2
env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore eval3.py --ckpt "$ckpt" --suite "$suite" "$@" 2>&1 \
  | grep -v -i "warn\|Loading\|Reducing\|deprecated"
