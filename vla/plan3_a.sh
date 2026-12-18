#!/usr/bin/env bash
# Планировщик этапа 2 (шаг 2а): рамка действия — начало, конец удержания, период и предел повтора (plan3.py).
# Три зерна обучения, затем ансамбль на группах шаблонов: dev (подбор), test, test2, test3 (прежние виды команд —
# сравнение с plan2_hens), test4 (итоговая группа удержания и повтора, её написал отдельный агент).
#   (setsid nohup ./plan3_a.sh > logs/plan3_a.log 2>&1 &)
cd "$(dirname "$0")"
RUN="env -u PYTHONPATH PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
for s in 0 1 2; do
  n=plan3_a$s
  $RUN plan3.py train --name $n --aug 0.5 --refmix 0.4 --compose 0.75 --robot_acts 1 --seed $s > logs/$n.log 2>&1; echo "exit=$?" >> logs/$n.log
  echo "$(date +%H:%M) $n: $(grep -c '^шаг' logs/$n.log) записей, $(tail -1 logs/$n.log)"
done
E=plan3_a0,plan3_a1,plan3_a2
for g in dev test test2 test3 test4; do
  $RUN plan3.py test --name $E --tag plan3_aens --split $g > logs/plan3_aens_$g.log 2>&1; echo "exit=$?" >> logs/plan3_aens_$g.log
  echo "$(date +%H:%M) $g: $(tail -1 logs/plan3_aens_$g.log)"
done
echo "$(date +%H:%M) plan3_a: готово"
