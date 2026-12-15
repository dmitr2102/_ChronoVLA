#!/usr/bin/env bash
# Проверка одной контрольной точки: ./run_eval.sh <файл.pt> <набор> [доп. аргументы evalvla.py]
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
ckpt=$1; suite=$2; shift 2
env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore evalvla.py --ckpt "$ckpt" --suite "$suite" "$@" 2>&1 \
  | grep -v -i "warn\|Loading\|Reducing\|deprecated"
