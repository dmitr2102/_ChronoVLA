#!/usr/bin/env bash
# Роли намерения (как START/HIT в prototype/tl.py): «положить к t*», «схватить в t*», «тронуться в t*».
# Сбор демонстраций, обучение варианта role и наблюдателя, проверки.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
SIM="env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-sim/bin/python -W ignore"
PY="env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
OUT=data/raw_rtrain
# 1. сбор: 8 процессов по 150 эпизодов; «схватить» с допуском в один шаг, остальное — точно
if [ ! -f "$OUT/.done" ]; then
  mkdir -p "$OUT"
  for p in 0 1 2 3 4 5 6 7; do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      $SIM sim.py collect --suite rtrain --n 150 --start $((p * 150)) --out "$OUT" --keep_err 0.05 > "logs/collect_rtrain_$p.log" 2>&1 &
  done
  wait
  tail -q -n 2 logs/collect_rtrain_*.log | grep "{"
  echo "собрано $(ls $OUT | grep -c ep_)"; touch "$OUT/.done"
fi
# 2. генератор действий + планировщик (якорь, число, роль)
./run_train.sh role role --data "$OUT" --steps 10000 --batch 32 --save_every 2500 --sup 1
# 3. наблюдатель на новых данных
$PY train_watch.py --data "$OUT" --steps 3000 --name watch3 > logs/train_watch3.log 2>&1
echo "exit=$?" >> logs/train_watch3.log
# 4. проверки
c=runs/role/step_010000.pt
ev() { ./run_eval.sh "$@" >> logs/eval_role.log 2>&1; }
if [ -f "$c" ]; then
  W="--mode self --watcher runs/watch3/watcher.pt"
  ev $c rseen --n 96 --mode oracle
  ev $c rseen --n 96 $W
  ev $c rheld --n 96 $W
  ev $c dgrasp --n 24 $W
  ev $c dgrasp_ctl --n 24 $W
  ev $c rnovel2 --n 96 $W
  ev $c rx2 --n 48 $W
  ev $c rseen --n 96 $W --sleep 1
fi
echo "exit=0" >> logs/eval_role.log
echo "roles: готово"
