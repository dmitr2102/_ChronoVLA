#!/usr/bin/env bash
# Очередь шага 1б. Ждёт конца обучения tl2_a, запускает обучение контроля none_a и проверки tl2_a; после конца
# обучения контроля — проверки none_a. Каждая проверка пишет свой файл в results/ и журнал logs/e2_<метка>.log.
#   (setsid nohup ./stage1b.sh > logs/stage1b.log 2>&1 &)
cd "$(dirname "$0")"
T=runs/tl2_a/step_010000.pt
N=runs/none_a/step_010000.pt
P=${PLANNER:-plan2_h0,plan2_h1,plan2_h2}
W=runs/watch_m/watcher.pt
ev() {   # ev <метка> <веса> <набор> [аргументы eval2.py]
  local tag=$1; shift
  flock logs/.eval.lock ./run_eval2.sh "$@" > "logs/e2_$tag.log" 2>&1
  echo "$(date +%H:%M) $tag: $(tail -1 logs/e2_$tag.log | cut -c1-90)"
}
tl() { local tag=$1; shift; ev "tl2_$tag" $T "$@" --planner $P --watcher $W; }

while [ ! -f $T ]; do sleep 30; done
sleep 20
echo "$(date +%H:%M) tl2_a готов"
(setsid nohup ./run_train2.sh none_a none --data data/raw_mtrain --steps 10000 --batch 32 --save_every 2500 > /dev/null 2>&1 &)

# 1. два намерения в команде и две команды, отложенные шаблоны
tl m2held  m2held  --n 96
tl mc2held mc2held --n 96
# 2. категория 1 по новому соглашению
tl m1seen m1seen --n 96
tl m1held m1held --n 96
tl m1w600 m1w600 --n 48 --sleep 1
# 3. вмешательства в линию времени
tl mshift_base mshift --n 48
tl mshift_0p mshift --n 48 --shift 0:2  --tag _shift0p2
tl mshift_1m mshift --n 48 --shift 1:-2 --tag _shift1m2
tl mswap_base mswap --n 48
tl mswap      mswap --n 96 --swap 1 --tag _swap
tl m1seen_erase   m1seen   --n 96 --erase all --tag _erase
tl muntimed_erase muntimed --n 48 --erase all --tag _erase
# 4. ожидание 10 минут со сном; сон на обычных длительностях
tl m2w600  m2w600  --n 48 --sleep 1
tl mc2w600 mc2w600 --n 48 --sleep 1
tl m2held_sleep  m2held  --n 96 --sleep 1
tl m1seen_sleep  m1seen  --n 96 --sleep 1
# 5. незнакомые формулировки действия; смесь как в обучении
tl mact  mact  --n 96
tl mseen mseen --n 96
# 6. контроли: подсказка симулятора вместо планировщика и наблюдателя; прежние правила фиксации позы
tl m2held_oracle m2held --n 48 --mode oracle
tl m2held_fix1 m2held --n 48 --fix_pose 1 --tag _fix1
tl m2held_fix0 m2held --n 48 --fix_pose 0 --tag _fix0
echo "$(date +%H:%M) проверки tl2_a закончены"

# 7. контроль: обычная SmolVLA с полным текстом на тех же демонстрациях
while [ ! -f $N ]; do sleep 30; done
sleep 20
for s in m2held mc2held m1seen; do ev "none_$s" $N $s --n 96; done
for s in m1held mseen mact muntimed; do ev "none_$s" $N $s --n 48; done
echo "$(date +%H:%M) stage1b: готово"
