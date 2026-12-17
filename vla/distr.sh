#!/usr/bin/env bash
# Реакция на лампу-помеху (ROADMAP, этап 0): вариант plan, в каждом пакете 15 % кадров
# «лампа-помеха горит, названная ещё нет» с меткой «стоять». Всё остальное — как у plan в dual.sh.
# Обучение ~75 минут, затем четыре проверки без сна со вторым наблюдателем и разбор ранних движений.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
NAME=plan_d
c=runs/$NAME/step_010000.pt
if [ -e "runs/$NAME" ]; then echo "runs/$NAME уже есть: готовые веса не перезаписываются"; exit 1; fi
./run_train.sh $NAME plan --data data/raw_dtrain --steps 10000 --batch 32 --save_every 2500 --sup 1 --distr 0.15
ev() { flock logs/.eval.lock ./run_eval.sh "$@" >> "logs/eval_$NAME.log" 2>&1; }
if [ -f "$c" ]; then
  W="--mode self --watcher runs/watch2/watcher.pt --tag _w2"
  ev $c dseen --n 96 $W
  ev $c dheld --n 96 $W
  ev $c dholes --n 96 $W
  ev $c dx2 --n 48 $W
  echo "exit=0" >> "logs/eval_$NAME.log"
  python3 early_moves.py plan_d > logs/early_moves_plan_d.txt 2>&1
fi
echo "distr: готово"
