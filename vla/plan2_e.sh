#!/usr/bin/env bash
# Шаг 1а, итоговый вариант планировщика: три запуска обучения с разными зёрнами, проверка на группах подбора
# (dev, test). Итоговая группа test2 запускается отдельно, один раз: ./plan2_e.sh final
cd "$(dirname "$0")"
RUN="env -u PYTHONPATH PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
for s in 0 1 2; do
  n=plan2_e$s
  if [ "${1:-}" = final ]; then
    $RUN plan2.py test --name $n --split test2 > logs/${n}_test2.log 2>&1; echo "exit=$?" >> logs/${n}_test2.log
  else
    $RUN plan2.py train --name $n --aug 0.35 --refmix 0.4 --seed $s > logs/$n.log 2>&1; echo "exit=$?" >> logs/$n.log
    $RUN plan2.py test --name $n --split test > logs/${n}_test.log 2>&1; echo "exit=$?" >> logs/${n}_test.log
  fi
done
echo "plan2_e: готово"
