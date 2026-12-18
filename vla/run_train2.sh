#!/usr/bin/env bash
# Обучение шага 1б: ./run_train2.sh <имя> <tl2|none> [доп. аргументы train2.py]
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
name=$1; variant=$2; shift 2
env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore train2.py --name "$name" --variant "$variant" "$@" > "logs/train_$name.log" 2>&1
echo "exit=$?" >> "logs/train_$name.log"
