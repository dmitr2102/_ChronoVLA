#!/usr/bin/env bash
# Задача с двумя лампами: модель сама замечает событие и сама связывает число с якорем.
# Обучение планировщика (с подсказками и без), наблюдателя, затем проверки. Запуск: ./dual.sh
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
PY="env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
ev() { flock logs/.eval.lock ./run_eval.sh "$@" >> "logs/eval_$NAME.log" 2>&1; }

# 1. генератор действий + планировщик намерений, с подсказками для указателей
./run_train.sh plan plan --data data/raw_dtrain --steps 10000 --batch 32 --save_every 2500 --sup 1
# 2. наблюдатель (стадия «восприятие»; от планировщика не зависит)
$PY train_watch.py --data data/raw_dtrain --steps 3000 > logs/train_watch.log 2>&1
echo "exit=$?" >> logs/train_watch.log

NAME=plan
c=runs/plan/step_010000.pt
if [ -f "$c" ]; then
  ev "$c" dseen --n 96 --mode oracle
  ev "$c" dseen --n 96 --mode self
  ev "$c" dheld --n 96 --mode self
  ev "$c" dholes --n 96 --mode self
  ev "$c" dx2 --n 48 --mode self
  ev "$c" dseen --n 96 --mode self --sleep 1
  ev "$c" dw600 --n 24 --mode self --sleep 1
  echo "exit=0" >> logs/eval_plan.log
fi

# 3. тот же вариант без подсказок для указателей: связывание только из потери по действиям (стадия 5)
./run_train.sh plan_nosup plan --data data/raw_dtrain --steps 10000 --batch 32 --save_every 2500 --sup 0
NAME=plan_nosup
c=runs/plan_nosup/step_010000.pt
if [ -f "$c" ]; then
  ev "$c" dseen --n 96 --mode self
  ev "$c" dheld --n 96 --mode self
  ev "$c" dholes --n 96 --mode self
  echo "exit=0" >> logs/eval_plan_nosup.log
fi
echo "dual: готово"
