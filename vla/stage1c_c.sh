#!/usr/bin/env bash
# Дополнение к очереди шага 1в: модель с адаптерами (tlora_a) на наборах с одним действием со временем.
#   (setsid nohup ./stage1c_c.sh > logs/stage1c_c.log 2>&1 &)
cd "$(dirname "$0")"
TL=runs/tlora_a/step_010000.pt
P=plan2_h0,plan2_h1,plan2_h2
W=runs/watch_m/watcher.pt
ev() {   # ev <метка> <веса> <набор> [аргументы eval2.py]
  local tag=$1; shift
  flock logs/.eval.lock ./run_eval2.sh "$@" --planner $P --watcher $W > "logs/e3_$tag.log" 2>&1
  echo "$(date +%H:%M) $tag: $(tail -1 logs/e3_$tag.log | cut -c1-90)"
}
while [ ! -f $TL ]; do sleep 30; done; sleep 20
ev tlora_m1tap  $TL m1tap  --n 48
ev tlora_m1pick $TL m1pick --n 48
echo "$(date +%H:%M) stage1c_c: готово"
