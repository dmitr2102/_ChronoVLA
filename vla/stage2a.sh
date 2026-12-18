#!/usr/bin/env bash
# Очередь этапа 2, шаг 2а (удержание и повтор): проверки модели tl3_a. Ждёт конца её обучения и по очереди проверяет:
#   1) новые категории: отложенные шаблоны итоговой группы test5 при знакомых формулировках действия (mholdt5,
#      mrept5 — по ним считается критерий), отложенные шаблоны и формулировки (mholdh5, mreph5 — test5; mholdh,
#      mreph — test4, по ней доводился планировщик), знакомые (mhold, mrep, m3seen), «подними» со временем (mlift);
#   2) категорию 1 на прежних наборах (m1seen, m2held, mc2held);
#   3) сочетание, которого не было в обучении: повтор с началом от лампы (mreplamp);
#   4) подсказку симулятора вместо планировщика и наблюдателя (oracle);
#   5) вмешательства в запись «закончить»: сдвиг на +2 с и на −1 с, стёртая запись;
#   6) сон и масштаб: те же наборы со сном; удержание 10 минут (mholdw5) и период 2 минуты (mrepw5).
# Планировщик — ансамбль plan3_c. У каждой проверки свой файл в results/ и журнал logs/e4_<метка>.log.
# Обучение следующих моделей (tl3_b, none_b) и их проверки — очередь stage2a_b.sh.
#   (setsid nohup ./stage2a.sh > logs/stage2a.log 2>&1 &)
cd "$(dirname "$0")"
C=runs/tl3_a/step_012500.pt
P=plan3_c0,plan3_c1,plan3_c2
W=runs/watch_m/watcher.pt
ev() {   # ev <метка> <веса> <набор> [аргументы eval3.py]
  local tag=$1; shift
  flock logs/.eval.lock ./run_eval3.sh "$@" --planner $P --watcher $W > "logs/e4_$tag.log" 2>&1
  echo "$(date +%H:%M) $tag: $(tail -1 logs/e4_$tag.log | cut -c1-90)"
}
while [ ! -f $C ]; do sleep 30; done
while pgrep -f "train3.py --name tl3_a" > /dev/null; do sleep 10; done
echo "$(date +%H:%M) обучение tl3_a закончилось"

# 1. новые категории
ev mholdt5 $C mholdt5 --n 96
ev mrept5  $C mrept5  --n 96
ev mholdh5 $C mholdh5 --n 96
ev mreph5  $C mreph5  --n 96
ev mhold   $C mhold   --n 96
ev mrep    $C mrep    --n 96
ev m3seen  $C m3seen  --n 96
ev mlift   $C mlift   --n 48
ev mholdh  $C mholdh  --n 96
ev mreph   $C mreph   --n 96
# 2. категория 1
ev m1seen  $C m1seen  --n 96
ev m2held  $C m2held  --n 96
ev mc2held $C mc2held --n 96
# 3. сочетание, которого не было в обучении
ev mreplamp $C mreplamp --n 96
# 4. подсказка симулятора вместо планировщика и наблюдателя
ev mholdt5_or $C mholdt5 --n 96 --mode oracle
ev mrept5_or  $C mrept5  --n 96 --mode oracle
ev mholdh5_or $C mholdh5 --n 96 --mode oracle
ev mreph5_or  $C mreph5  --n 96 --mode oracle
ev mreplamp_or $C mreplamp --n 96 --mode oracle
# 5. вмешательства в запись «закончить» (она вторая в расписании эпизода с удержанием)
ev mhold_shp $C mhold --n 96 --shift 1:2  --tag _shift1p2
ev mhold_shm $C mhold --n 96 --shift 1:-1 --tag _shift1m1
ev mhold_er  $C mhold --n 96 --erase 1    --tag _erase1
# 6. сон и масштаб
ev mholdt5_sl $C mholdt5 --n 96 --sleep 1
ev mrept5_sl  $C mrept5  --n 96 --sleep 1
ev mholdw5    $C mholdw5 --n 24 --sleep 1
ev mrepw5     $C mrepw5  --n 24 --sleep 1
echo "$(date +%H:%M) stage2a: готово"
