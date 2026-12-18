#!/usr/bin/env bash
# Разбор к шагу 1в: «подними куб к моменту» как «начать за длительность действия до момента» (--acc_lead).
# Длительность — медиана шага «куб поднят» в исполнениях той же моделью команд «подними куб» без времени (muntimed).
#   (setsid nohup ./stage1c_d.sh > logs/stage1c_d.log 2>&1 &)
cd "$(dirname "$0")"
P=plan2_h0,plan2_h1,plan2_h2
W=runs/watch_m/watcher.pt
ev() {   # ev <метка> <веса> <набор> [аргументы eval2.py]
  local tag=$1; shift
  flock logs/.eval.lock ./run_eval2.sh "$@" --planner $P --watcher $W > "logs/e3_$tag.log" 2>&1
  echo "$(date +%H:%M) $tag: $(tail -1 logs/e3_$tag.log | cut -c1-90)"
}
ev time_mlift_lead31 runs/time_a/step_010000.pt mlift --n 48 --acc_lead 31 --tag _lead31
ev tl2a_mlift_lead32 runs/tl2_a/step_010000.pt  mlift --n 48 --acc_lead 32 --tag _lead32
echo "$(date +%H:%M) stage1c_d: готово"
