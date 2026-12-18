#!/usr/bin/env bash
# Планировщик этапа 2, второй заход (plan3_b): в обучении составные хвосты удержания и повтора и случайные
# формулировки удержания (--aug3 1). Причина: ансамбль plan3_a на итоговой группе test4 разобрал целиком 70 % команд
# с удержанием и 53 % с повтором (RESULTS.md, раздел 11). Группа test4 после этого прогона просмотрена и служит
# группой подбора; итоговая — test5 (её пишет другой агент), на ней ансамбль проверяется отдельно, один раз.
#   (setsid nohup ./plan3_b.sh > logs/plan3_b.log 2>&1 &)
cd "$(dirname "$0")"
RUN="env -u PYTHONPATH PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
for s in 0 1 2; do
  n=plan3_b$s
  $RUN plan3.py train --name $n --steps 5000 --aug 0.5 --refmix 0.4 --compose 0.75 --robot_acts 1 --aug3 1 --seed $s > logs/$n.log 2>&1; echo "exit=$?" >> logs/$n.log
  echo "$(date +%H:%M) $n: $(grep -c '^шаг' logs/$n.log) записей, $(tail -1 logs/$n.log)"
done
E=plan3_b0,plan3_b1,plan3_b2
for g in dev test3 test4; do
  $RUN plan3.py test --name $E --tag plan3_bens --split $g > logs/plan3_bens_$g.log 2>&1; echo "exit=$?" >> logs/plan3_bens_$g.log
  echo "$(date +%H:%M) $g: $(tail -1 logs/plan3_bens_$g.log)"
done
echo "$(date +%H:%M) plan3_b: готово"
