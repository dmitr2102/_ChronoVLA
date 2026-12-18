#!/usr/bin/env bash
# После очереди stage1b.sh: первое измерение для шага 1в на модели шага 1б — «подними куб» со временем
# (в обучении это действие было только без времени). Обучения здесь нет.
cd "$(dirname "$0")"
while ! grep -q "stage1b: готово" logs/stage1b.log; do sleep 30; done
flock logs/.eval.lock ./run_eval2.sh runs/tl2_a/step_010000.pt mlift --n 48 --planner plan2_h0,plan2_h1,plan2_h2 --watcher runs/watch_m/watcher.pt > logs/e2_tl2_mlift.log 2>&1
flock logs/.eval.lock ./run_eval2.sh runs/none_a/step_010000.pt mlift --n 48 > logs/e2_none_mlift.log 2>&1
echo "$(date +%H:%M) stage1b_extra: готово" >> logs/stage1b.log
