#!/usr/bin/env bash
# Все снимки сцены для figures/ заново: эпизоды решателя и эпизоды моделей.
# Эпизод модели снимается в два приёма: короткая проверка с записью команд рукам по шагам (CHRONO_TRACE=1, файл
# результата с окончанием _smoke_trace — в сводки не попадает), затем повтор этих команд в симуляторе со снимками.
# Проверки ждут общую очередь (flock), как все остальные. Около 20 минут.
#   (setsid nohup figures/shots.sh > vla/logs/shots.log 2>&1 &)
cd "$(dirname "$0")/../vla"
export PYTHONNOUSERSITE=1
SH="env -u PYTHONPATH $HOME/miniconda3/envs/chronovla-sim/bin/python -W ignore ../figures/shots.py"
P=plan2_h0,plan2_h1,plan2_h2
W=runs/watch_m/watcher.pt
trace() {   # trace <прогон> <набор> <первый эпизод>: четыре эпизода с записью команд по шагам
  local f=results/$1_step_010000__$2__awake_self_smoke_trace.json
  [ -f "$f" ] || CHRONO_TRACE=1 flock logs/.eval.lock ./run_eval2.sh runs/$1/step_010000.pt $2 --start $3 --n 4 \
      --planner $P --watcher $W --tag _smoke_trace > logs/e3_trace_$1_$2.log 2>&1
  echo "$(date +%H:%M) $f"
}

# 1. решатель: три действия по командам без времени
$SH solver muntimed 1  solver_place --at "2,grasp-6,grasp+3,(grasp+place)//2,place,end" | grep -v -i warn
$SH solver muntimed 2  solver_tap   --at "2,touch-8,touch,end" | grep -v -i warn
$SH solver muntimed 10 solver_lift  --at "2,grasp-6,grasp+1,lift+12" | grep -v -i warn

# 2. модель шага 1б: «поставь через 6,5 с после зелёной лампы»; два намерения в одной команде
trace tl2_a m1seen 4
$SH replay results/tl2_a_step_010000__m1seen__awake_self_smoke_trace.json 4 tl2_a_place_by_moment \
    --at "lg-20,lg+3,s0+35,t0-15,t0,t0+35" | grep -v -i warn
trace tl2_a m2held 27
$SH replay results/tl2_a_step_010000__m2held__awake_self_smoke_trace.json 27 tl2_a_two_intents \
    --at "lg+3,s0+30,t0,s1-15,t1,t1+30" | grep -v -i warn

# 3. шаг 1в: «подними куб через 6,8 с после жёлтой лампы» — три модели на одном эпизоде
for m in time_a tlora_a tl2_a; do
  trace $m mlift 4
  $SH replay results/${m}_step_010000__mlift__awake_self_smoke_trace.json 4 ${m}_lift_by_moment \
      --at "t0-40,t0-8,t0+3,t0+14,t0+50" | grep -v -i warn
done
# 4. шаг 1в: «нажми» со временем — time_a и time_h (у time_h таких примеров в обучении не было).
#    Эпизод 0 набора m1tap — «начать в момент», эпизод 5 — «выполнить к моменту» (эпизоды 0–3 все «начать в момент»,
#    поэтому вторая запись — эпизоды 4–7 с отдельным окончанием _smoke_trace_s4).
trace_s4() {   # то же, что trace, но эпизоды 4–7 и окончание _smoke_trace_s4
  local f=results/$1_step_010000__$2__awake_self_smoke_trace_s4.json
  [ -f "$f" ] || CHRONO_TRACE=1 flock logs/.eval.lock ./run_eval2.sh runs/$1/step_010000.pt $2 --start 4 --n 4 \
      --planner $P --watcher $W --tag _smoke_trace_s4 > logs/e3_trace_$1_$2_s4.log 2>&1
  echo "$(date +%H:%M) $f"
}
for m in time_a time_h; do
  trace $m m1tap 0
  trace_s4 $m m1tap
  $SH replay results/${m}_step_010000__m1tap__awake_self_smoke_trace.json 0 ${m}_tap_begin \
      --at "cmd+40,(cmd+t0)//2,t0-24,t0-8,t0+3,t0+19,t0+40,end" | grep -v -i warn
  $SH replay results/${m}_step_010000__m1tap__awake_self_smoke_trace_s4.json 5 ${m}_tap_by \
      --at "cmd+40,s0-20,s0+10,t0-8,t0+3,t0+40,end" | grep -v -i warn
done
echo "$(date +%H:%M) снимки готовы"
