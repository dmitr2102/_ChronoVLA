#!/usr/bin/env bash
# Планировщик этапа 2, четвёртый заход (plan3_d): грамматика и настройки те же, что у plan3_c; добавлен выход
# «держать» по действию (--hold 1): создаёт ли действие состояние, которое держат, — с длительностью или без неё.
# Он нужен варианту модели tl3p: запись «держать» ставится на линию времени вместе с намерением начала.
# Группы подбора: dev, test3, test4. На итоговой группе test5 очередь ничего не запускает.
#   (setsid nohup ./plan3_d.sh > logs/plan3_d.log 2>&1 &)
cd "$(dirname "$0")"
RUN="env -u PYTHONPATH PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
for s in 0 1 2; do
  n=plan3_d$s
  $RUN plan3.py train --name $n --steps 5000 --aug 0.5 --refmix 0.4 --compose 0.75 --robot_acts 1 --aug3 1 --hold 1 --seed $s > logs/$n.log 2>&1; echo "exit=$?" >> logs/$n.log
  echo "$(date +%H:%M) $n: $(grep -c '^шаг' logs/$n.log) записей, $(tail -1 logs/$n.log)"
done
E=plan3_d0,plan3_d1,plan3_d2
for g in dev test3 test4; do
  $RUN plan3.py test --name $E --tag plan3_dens --split $g > logs/plan3_dens_$g.log 2>&1; echo "exit=$?" >> logs/plan3_dens_$g.log
  echo "$(date +%H:%M) $g: $(tail -1 logs/plan3_dens_$g.log)"
done
echo "$(date +%H:%M) plan3_d: готово"
