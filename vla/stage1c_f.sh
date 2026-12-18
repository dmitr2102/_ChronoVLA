#!/usr/bin/env bash
# Дополнение к очереди шага 1в: после обучения tl2_b (stage1c_b.sh) обучается tlora_h и проверяется.
#   tlora_h — надстройка с адаптерами (ранг 16) поверх замороженного skill_a; в обучении нет ни одного эпизода,
#             где у действия «нажми» есть время (как time_h, но с адаптерами, как tlora_a).
#   (setsid nohup ./stage1c_f.sh > logs/stage1c_f.log 2>&1 &)
cd "$(dirname "$0")"
S=runs/skill_a/step_010000.pt
TH=runs/tlora_h/step_010000.pt
P=plan2_h0,plan2_h1,plan2_h2
W=runs/watch_m/watcher.pt
ev() {   # ev <метка> <веса> <набор> [аргументы eval2.py]
  local tag=$1; shift
  flock logs/.eval.lock ./run_eval2.sh "$@" --planner $P --watcher $W > "logs/e3_$tag.log" 2>&1
  echo "$(date +%H:%M) $tag: $(tail -1 logs/e3_$tag.log | cut -c1-90)"
}
wait_for() { while [ ! -f "$1" ]; do sleep 30; done; sleep 20; echo "$(date +%H:%M) готов $1"; }

wait_for runs/tl2_b/step_010000.pt
while pgrep -f "train2.py --name tl2_b" > /dev/null; do sleep 10; done
sleep 20
echo "$(date +%H:%M) обучение tl2_b закончилось, начинаю tlora_h"

(
  ./run_train2.sh tlora_h tl2 --data data/raw_mtrain --no_timed tap --init $S --train tl+lora --lora 16 --steps 10000 --batch 32 --save_every 2500
) &

wait_for $TH
ev tlorah_m1tap    $TH m1tap    --n 48
ev tlorah_mlift    $TH mlift    --n 48
ev tlorah_m1pick   $TH m1pick   --n 48
ev tlorah_m1seen   $TH m1seen   --n 96
ev tlorah_muntimed $TH muntimed --n 48
wait
echo "$(date +%H:%M) stage1c_f: готово"
