#!/usr/bin/env bash
# Очередь шага 1в («время как надстройка»). Ждёт конца обучения умения skill_a, затем по очереди обучает:
#   time_a  — поверх skill_a, обучается только чтение линии времени (TL2In), остальное заморожено;
#   tlora_a — то же и адаптеры ранга 16 во всех линейных слоях генератора действий;
#   tl2_b   — второй запуск обучения шага 1б (другое зерно), хвост раздела 9.
# Проверки идут рядом с обучением по одной (flock); у каждой свой файл в results/ и журнал logs/e3_<метка>.log.
#   (setsid nohup ./stage1c.sh > logs/stage1c.log 2>&1 &)
cd "$(dirname "$0")"
S=runs/skill_a/step_010000.pt
TA=runs/time_a/step_010000.pt
TL=runs/tlora_a/step_010000.pt
B=runs/tl2_b/step_010000.pt
P=plan2_h0,plan2_h1,plan2_h2
W=runs/watch_m/watcher.pt
ev() {   # ev <метка> <веса> <набор> [аргументы eval2.py]
  local tag=$1; shift
  flock logs/.eval.lock ./run_eval2.sh "$@" --planner $P --watcher $W > "logs/e3_$tag.log" 2>&1
  echo "$(date +%H:%M) $tag: $(tail -1 logs/e3_$tag.log | cut -c1-90)"
}
wait_for() { while [ ! -f "$1" ]; do sleep 30; done; sleep 20; echo "$(date +%H:%M) готов $1"; }

wait_for $S
(
  ./run_train2.sh time_a tl2 --data data/raw_mtrain --init $S --train tl --steps 10000 --batch 32 --save_every 2500
  ./run_train2.sh tlora_a tl2 --data data/raw_mtrain --init $S --train tl+lora --lora 16 --steps 10000 --batch 32 --save_every 2500
  ./run_train2.sh tl2_b tl2 --data data/raw_mtrain --steps 10000 --batch 32 --save_every 2500 --seed 1
) &

# 1. умение без обучения времени: команды без времени; идёт ли оно за записью; нижняя граница на командах со временем
ev skill_muntimed       $S muntimed --n 48
ev skill_muntimed_erase $S muntimed --n 48 --erase all --tag _erase
ev skill_mlift          $S mlift    --n 48
ev skill_m1seen         $S m1seen   --n 96

# 2. части времени поверх замороженного умения: без адаптеров и с ними
for m in time tlora; do
  [ $m = time ] && C=$TA || C=$TL
  wait_for $C
  ev ${m}_mlift    $C mlift    --n 48
  ev ${m}_muntimed $C muntimed --n 48
  ev ${m}_m1seen   $C m1seen   --n 96
  ev ${m}_m2held   $C m2held   --n 96
  ev ${m}_mc2held  $C mc2held  --n 96
  ev ${m}_mswap    $C mswap    --n 96 --swap 1 --tag _swap
  ev ${m}_m1seen_erase $C m1seen --n 96 --erase all --tag _erase
done

# 3. второй запуск обучения шага 1б
wait_for $B
ev b_m2held  $B m2held  --n 96
ev b_mc2held $B mc2held --n 96
ev b_m1seen  $B m1seen  --n 96
ev b_mshift_base $B mshift --n 48
ev b_mshift_0p   $B mshift --n 48 --shift 0:2  --tag _shift0p2
ev b_mshift_1m   $B mshift --n 48 --shift 1:-2 --tag _shift1m2
ev b_mswap       $B mswap  --n 96 --swap 1 --tag _swap
ev b_m1seen_erase $B m1seen --n 96 --erase all --tag _erase
ev b_mlift   $B mlift --n 48
echo "$(date +%H:%M) stage1c: готово"
