#!/usr/bin/env bash
# Обучение этапа 2 (шаг 2а): ./run_train3.sh <имя> <tl3|none> [доп. аргументы train3.py]
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
name=$1; variant=$2; shift 2
env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore train3.py --name "$name" --variant "$variant" "$@" > "logs/train_$name.log" 2>&1
echo "exit=$?" >> "logs/train_$name.log"
