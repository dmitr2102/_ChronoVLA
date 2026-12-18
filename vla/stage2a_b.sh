#!/usr/bin/env bash
# Очередь этапа 2, шаг 2а, вторая часть. Запускается после конца обучения tl3_a (видеокарта: одно обучение и одна проверка).
#   1) обучение tl3_b — вариант tl3p: у действия с удержанием запись «держать» стоит на линии времени с самого начала
#      (вместе с намерением начала) и сменяется записью «закончить к моменту», когда случилось своё событие.
#      Причина: у tl3_a удержание при незнакомой формулировке действия срывается (нажал и отпустил) — о том, что
#      действие надо держать, генератор до своего события узнаёт только из слов. Данные, шаги и зерно — как у tl3_a;
#   2) обучение контроля none_b — обычная SmolVLA, полный текст команды, те же демонстрации;
#   3) проверки tl3_b (планировщик plan3_d — с выходом «держать»), пока учится none_b;
#   4) проверки none_b.
# Проверки ждут общую очередь (flock) вместе с проверками tl3_a из stage2a.sh.
#   (setsid nohup ./stage2a_b.sh > logs/stage2a_b.log 2>&1 &)
cd "$(dirname "$0")"
B=runs/tl3_b/step_012500.pt
N=runs/none_b/step_012500.pt
P=plan3_d0,plan3_d1,plan3_d2
W=runs/watch_m/watcher.pt
D=data/raw_mtrain,data/raw_m3train
ev() {   # ev <метка> <веса> <набор> [аргументы eval3.py]
  local tag=$1; shift
  flock logs/.eval.lock ./run_eval3.sh "$@" --planner $P --watcher $W > "logs/e4_$tag.log" 2>&1
  echo "$(date +%H:%M) $tag: $(tail -1 logs/e4_$tag.log | cut -c1-90)"
}
wait_for() { while [ ! -f "$1" ]; do sleep 30; done; while pgrep -f "train3.py --name $2 " > /dev/null; do sleep 10; done; echo "$(date +%H:%M) готов $1"; }

( ./run_train3.sh tl3_b tl3p --data $D --steps 12500 --batch 32 --save_every 2500
  echo "$(date +%H:%M) обучение tl3_b: $(tail -1 logs/train_tl3_b.log)"
  ./run_train3.sh none_b none --data $D --steps 12500 --batch 32 --save_every 2500
  echo "$(date +%H:%M) обучение none_b: $(tail -1 logs/train_none_b.log)" ) &

wait_for $B tl3_b
# удержание: шаблоны, формулировки, знакомое
ev b_mholdt5 $B mholdt5 --n 96
ev b_mholdh5 $B mholdh5 --n 96
ev b_mhold   $B mhold   --n 96
ev b_mholdh  $B mholdh  --n 96
ev b_mholdt5_or $B mholdt5 --n 96 --mode oracle
ev b_mholdh5_or $B mholdh5 --n 96 --mode oracle
# остальное не должно стать хуже: повтор, смесь, «подними» со временем, категория 1
ev b_mrept5  $B mrept5  --n 96
ev b_mreph5  $B mreph5  --n 96
ev b_m3seen  $B m3seen  --n 96
ev b_mlift   $B mlift   --n 48
ev b_m1seen  $B m1seen  --n 96
ev b_m2held  $B m2held  --n 96
ev b_mc2held $B mc2held --n 96
ev b_mreplamp $B mreplamp --n 96
# вмешательства в запись «закончить»; стёртая запись у tl3p — остаётся запись «держать»
ev b_mhold_shp $B mhold --n 96 --shift 1:2  --tag _shift1p2
ev b_mhold_shm $B mhold --n 96 --shift 1:-1 --tag _shift1m1
ev b_mhold_er  $B mhold --n 96 --erase 1    --tag _erase1
# сон и масштаб
ev b_mholdt5_sl $B mholdt5 --n 96 --sleep 1
ev b_mholdw5    $B mholdw5 --n 24 --sleep 1
ev b_mrepw5     $B mrepw5  --n 24 --sleep 1
echo "$(date +%H:%M) проверки tl3_b: готово"

wait_for $N none_b
ev none_mholdt5 $N mholdt5 --n 96
ev none_mrept5  $N mrept5  --n 96
ev none_m3seen  $N m3seen  --n 96
ev none_mlift   $N mlift   --n 48
wait
echo "$(date +%H:%M) stage2a_b: готово"
