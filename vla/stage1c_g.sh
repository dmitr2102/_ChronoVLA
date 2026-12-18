#!/usr/bin/env bash
# Хвост шага 1в (пункт 5 прошлого задания): второй запуск обучения надстройки с адаптерами — tlora_b, зерно 1,
# всё остальное как у tlora_a (stage1c.sh). Затем те же проверки, что у tlora_a: исполнитель eval2.py, планировщик
# plan2_h, чтобы цифры были сравнимы с разделом 10 RESULTS.md.
#   (setsid nohup ./stage1c_g.sh > logs/stage1c_g.log 2>&1 &)
cd "$(dirname "$0")"
S=runs/skill_a/step_010000.pt
TL=runs/tlora_b/step_010000.pt
P=plan2_h0,plan2_h1,plan2_h2
W=runs/watch_m/watcher.pt
ev() {   # ev <метка> <веса> <набор> [аргументы eval2.py]
  local tag=$1; shift
  flock logs/.eval.lock ./run_eval2.sh "$@" --planner $P --watcher $W > "logs/e3_$tag.log" 2>&1
  echo "$(date +%H:%M) $tag: $(tail -1 logs/e3_$tag.log | cut -c1-90)"
}
./run_train2.sh tlora_b tl2 --data data/raw_mtrain --init $S --train tl+lora --lora 16 --seed 1 --steps 10000 --batch 32 --save_every 2500
echo "$(date +%H:%M) обучение tlora_b: $(tail -1 logs/train_tlora_b.log)"
[ -f $TL ] || { echo "нет $TL — проверки не запускаются"; exit 1; }
ev tlorab_mlift    $TL mlift    --n 48
ev tlorab_muntimed $TL muntimed --n 48
ev tlorab_m1seen   $TL m1seen   --n 96
ev tlorab_m2held   $TL m2held   --n 96
ev tlorab_mc2held  $TL mc2held  --n 96
ev tlorab_mswap    $TL mswap    --n 96 --swap 1 --tag _swap
ev tlorab_m1seen_erase $TL m1seen --n 96 --erase all --tag _erase
ev tlorab_m1tap    $TL m1tap    --n 48
ev tlorab_m1pick   $TL m1pick   --n 48
echo "$(date +%H:%M) stage1c_g: готово"
