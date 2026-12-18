#!/usr/bin/env bash
# Шаг 1а, после итогового прогона на test3: разбивка по шаблонам (совпал ли шаблон агента с обучающим) и ансамбль
# трёх запусков plan2_g0–g2 (среднее выходов) на всех группах. Группа test3 к этому моменту уже просмотрена.
cd "$(dirname "$0")"
RUN="env -u PYTHONPATH PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false /home/dmitr2102/miniconda3/envs/chronovla-train/bin/python -W ignore"
E=plan2_g0,plan2_g1,plan2_g2
for s in 0 1 2; do
  $RUN plan2.py bytpl --name plan2_g$s --split test3 > logs/plan2_g${s}_test3_bytpl.log 2>&1; echo "exit=$?" >> logs/plan2_g${s}_test3_bytpl.log
done
$RUN plan2.py bytpl --name $E --tag plan2_gens --split test3 > logs/plan2_gens_test3_bytpl.log 2>&1; echo "exit=$?" >> logs/plan2_gens_test3_bytpl.log
for g in dev test test2 test3; do
  $RUN plan2.py test --name $E --tag plan2_gens --split $g > logs/plan2_gens_$g.log 2>&1; echo "exit=$?" >> logs/plan2_gens_$g.log
done
echo "plan2_g2: готово"
