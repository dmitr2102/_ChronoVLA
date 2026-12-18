#!/usr/bin/env bash
# Продолжение очереди шага 1в (stage1c.sh): после tlora_a обучается time_h, затем tl2_b.
#   time_h — как time_a (только чтение линии времени поверх замороженного skill_a), но в обучении нет ни одного
#            эпизода, где у действия «нажми» есть время: проверка, переносится ли время на отложенное действие.
# Первый аргумент — номер процесса обучения tlora_a, конца которого нужно дождаться.
#   (setsid nohup ./stage1c_b.sh <pid> > logs/stage1c_b.log 2>&1 &)
cd "$(dirname "$0")"
S=runs/skill_a/step_010000.pt
TA=runs/time_a/step_010000.pt
TH=runs/time_h/step_010000.pt
P=plan2_h0,plan2_h1,plan2_h2
W=runs/watch_m/watcher.pt
ev() {   # ev <метка> <веса> <набор> [аргументы eval2.py]
  local tag=$1; shift
  flock logs/.eval.lock ./run_eval2.sh "$@" --planner $P --watcher $W > "logs/e3_$tag.log" 2>&1
  echo "$(date +%H:%M) $tag: $(tail -1 logs/e3_$tag.log | cut -c1-90)"
}
wait_for() { while [ ! -f "$1" ]; do sleep 30; done; sleep 20; echo "$(date +%H:%M) готов $1"; }

(
  tail --pid="$1" -f /dev/null; sleep 20
  ./run_train2.sh time_h tl2 --data data/raw_mtrain --no_timed tap --init $S --train tl --steps 10000 --batch 32 --save_every 2500
  ./run_train2.sh tl2_b tl2 --data data/raw_mtrain --steps 10000 --batch 32 --save_every 2500 --seed 1
) &

# для сравнения: модели, у которых «нажми» со временем в обучении было, на тех же наборах
ev time_m1tap  $TA m1tap  --n 48
ev time_m1pick $TA m1pick --n 48
ev tl2a_m1tap  runs/tl2_a/step_010000.pt m1tap  --n 48
ev tl2a_m1pick runs/tl2_a/step_010000.pt m1pick --n 48

wait_for $TH
ev timeh_m1tap    $TH m1tap    --n 48
ev timeh_mlift    $TH mlift    --n 48
ev timeh_m1pick   $TH m1pick   --n 48
ev timeh_m1seen   $TH m1seen   --n 96
ev timeh_muntimed $TH muntimed --n 48
wait
echo "$(date +%H:%M) stage1c_b: готово"
