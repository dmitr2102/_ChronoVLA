#!/usr/bin/env bash
# Планировщик этапа 2, третий заход (plan3_c): то же, что plan3_b (--aug3 1: составные хвосты удержания и повтора,
# случайные формулировки удержания), плюс две правки грамматики обучения в cmds.py:
#   1) подключена вторая итоговая группа test5, и её части, до которых составная грамматика дотягивается дословно,
#      из потока обучения выбрасываются (_held3, HELD_TPL) — plan3_b0 обучался без этого фильтра и для test5 не годится;
#   2) в командах с повтором действие получает хвосты («…with the gripper closed»): plan3_b0 на test4 резал такой
#      хвост в 92 % команд (results/plan3_b0__test4.json), потому что «with …» после действия всегда было периодом.
# Группы подбора: dev, test, test2, test3, test4. На итоговой группе test5 эта очередь ничего не запускает: её
# запускают один раз вручную после того, как по группам подбора решено, что планировщик больше не меняется.
#   (setsid nohup ./plan3_c.sh > logs/plan3_c.log 2>&1 &)
cd "$(dirname "$0")"
RUN="env -u PYTHONPATH PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
for s in 0 1 2; do
  n=plan3_c$s
  $RUN plan3.py train --name $n --steps 5000 --aug 0.5 --refmix 0.4 --compose 0.75 --robot_acts 1 --aug3 1 --seed $s > logs/$n.log 2>&1; echo "exit=$?" >> logs/$n.log
  echo "$(date +%H:%M) $n: $(grep -c '^шаг' logs/$n.log) записей, $(tail -1 logs/$n.log)"
  $RUN plan3.py test --name $n --tag $n --split test4 > logs/${n}_test4.log 2>&1; echo "exit=$?" >> logs/${n}_test4.log
done
E=plan3_c0,plan3_c1,plan3_c2
for g in dev test test2 test3 test4; do
  $RUN plan3.py test --name $E --tag plan3_cens --split $g > logs/plan3_cens_$g.log 2>&1; echo "exit=$?" >> logs/plan3_cens_$g.log
  echo "$(date +%H:%M) $g: $(tail -1 logs/plan3_cens_$g.log)"
done
echo "$(date +%H:%M) plan3_c: готово"
