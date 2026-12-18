#!/usr/bin/env bash
# Разбор к шагу 1в, продолжение stage1c_d.sh: «выполнить к моменту» как «начать за длительность действия до момента»
# на действиях, у которых время в обучении было (модель time_a). Длительность — медиана по исполнениям той же
# моделью команд без времени (muntimed): «нажми» — 20 шагов до касания, «поставь» — 55 до куба на диске,
# «схвати и поставь» — 22 до схвата.
#   (setsid nohup ./stage1c_e.sh > logs/stage1c_e.log 2>&1 &)
cd "$(dirname "$0")"
T=runs/time_a/step_010000.pt
P=plan2_h0,plan2_h1,plan2_h2
W=runs/watch_m/watcher.pt
ev() {   # ev <метка> <веса> <набор> [аргументы eval2.py]
  local tag=$1; shift
  flock logs/.eval.lock ./run_eval2.sh "$@" --planner $P --watcher $W > "logs/e3_$tag.log" 2>&1
  echo "$(date +%H:%M) $tag: $(tail -1 logs/e3_$tag.log | cut -c1-90)"
}
ev time_m1tap_lead20  $T m1tap  --n 48 --acc_lead 20 --tag _lead20
ev time_m1pick_lead22 $T m1pick --n 48 --acc_lead 22 --tag _lead22
ev time_m1seen_lead55 $T m1seen --n 96 --acc_lead 55 --tag _lead55
echo "$(date +%H:%M) stage1c_e: готово"
