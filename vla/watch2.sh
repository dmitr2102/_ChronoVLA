#!/usr/bin/env bash
# Наблюдатель, обученный и на эпизодах с якорем «сейчас» (рука движется при выключенных лампах),
# и проверка прежней модели plan с ним без сна.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
PY="env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
$PY train_watch.py --data data/raw_dtrain --steps 3000 --name watch2 > logs/train_watch2.log 2>&1
echo "exit=$?" >> logs/train_watch2.log
c=runs/plan/step_010000.pt
W="--mode self --watcher runs/watch2/watcher.pt --tag _w2"
for a in "dseen --n 96" "dheld --n 96" "dholes --n 96" "dx2 --n 48"; do
  ./run_eval.sh $c $a $W >> logs/eval_plan_w2.log 2>&1
done
echo "exit=0" >> logs/eval_plan_w2.log
