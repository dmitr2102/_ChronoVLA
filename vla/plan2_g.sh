#!/usr/bin/env bash
# Шаг 1а, вариант g: в обучении составные шаблоны (cmds.compose_tpl). Три запуска с разными зёрнами, проверка на
# группах подбора (dev, test, test2). Итоговая группа test3 запускается отдельно, один раз: ./plan2_g.sh final
# Главный запуск назначен заранее: plan2_g0.
cd "$(dirname "$0")"
RUN="env -u PYTHONPATH PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
for s in 0 1 2; do
  n=plan2_g$s
  if [ "${1:-}" = final ]; then
    $RUN plan2.py test --name $n --split test3 > logs/${n}_test3.log 2>&1; echo "exit=$?" >> logs/${n}_test3.log
  else
    $RUN plan2.py train --name $n --aug 0.5 --refmix 0.4 --compose 0.75 --seed $s > logs/$n.log 2>&1; echo "exit=$?" >> logs/$n.log
    for g in test test2; do
      $RUN plan2.py test --name $n --split $g > logs/${n}_$g.log 2>&1; echo "exit=$?" >> logs/${n}_$g.log
    done
  fi
done
echo "plan2_g: готово"
