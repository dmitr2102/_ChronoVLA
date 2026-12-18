#!/usr/bin/env bash
# Планировщик для шага 1б: как plan2_g, но в обучении формулировки действий из набора для робота (tasks.ROBOT_ACTS).
# Причина: ансамбль plan2_g обрезал «from above» в двух формулировках этого набора (5 % команд набора mtrain).
# Все группы шаблонов к этому моменту просмотрены: цифры plan2_h — не итоговые, а для выбора планировщика роботу.
cd "$(dirname "$0")"
RUN="env -u PYTHONPATH PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
for s in 0 1 2; do
  n=plan2_h$s
  $RUN plan2.py train --name $n --aug 0.5 --refmix 0.4 --compose 0.75 --robot_acts 1 --seed $s > logs/$n.log 2>&1; echo "exit=$?" >> logs/$n.log
done
E=plan2_h0,plan2_h1,plan2_h2
for g in dev test test2 test3; do
  $RUN plan2.py test --name $E --tag plan2_hens --split $g > logs/plan2_hens_$g.log 2>&1; echo "exit=$?" >> logs/plan2_hens_$g.log
done
$RUN plan2.py bytpl --name $E --tag plan2_hens --split test3 > logs/plan2_hens_test3_bytpl.log 2>&1
echo "plan2_h: готово"
