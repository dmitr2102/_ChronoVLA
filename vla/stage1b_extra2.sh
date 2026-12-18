#!/usr/bin/env bash
# После stage1b_extra.sh: база для вмешательства «стёртое намерение» на заданиях без времени — тот же набор
# muntimed без вмешательства (в основной очереди его не было).
cd "$(dirname "$0")"
while ! grep -q "stage1b_extra: готово" logs/stage1b.log; do sleep 30; done
flock logs/.eval.lock ./run_eval2.sh runs/tl2_a/step_010000.pt muntimed --n 48 --planner plan2_h0,plan2_h1,plan2_h2 --watcher runs/watch_m/watcher.pt > logs/e2_tl2_muntimed.log 2>&1
echo "$(date +%H:%M) stage1b_extra2: готово" >> logs/stage1b.log
