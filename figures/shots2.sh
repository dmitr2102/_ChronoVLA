#!/usr/bin/env bash
# Снимки сцены для раздела 11 (этап 2, шаг 2а): удержание и повтор у модели tl3_a на незнакомых шаблонах (test5).
# Как в shots.sh: короткая проверка с записью команд рукам по шагам (CHRONO_TRACE=1, окончание файла _smoke_trace…),
# затем повтор этих команд в симуляторе со снимками. Проверки ждут общую очередь (flock).
#   (setsid nohup figures/shots2.sh > vla/logs/shots2.log 2>&1 &)
cd "$(dirname "$0")/../vla"
export PYTHONNOUSERSITE=1
SH="env -u PYTHONPATH $HOME/miniconda3/envs/chronovla-sim/bin/python -W ignore ../figures/shots.py"
W=runs/watch_m/watcher.pt
trace() {   # trace <прогон> <планировщик> <набор> <эпизод> [аргументы eval3.py]: один эпизод с записью команд по шагам
  local run=$1 pl=$2 suite=$3 i=$4; shift 4
  local tag=_smoke_trace_s$i
  local f=$(ls results/${run}_step_012500__${suite}__awake_*${tag}.json 2>/dev/null | head -1)
  [ -n "$f" ] || CHRONO_TRACE=1 flock logs/.eval.lock ./run_eval3.sh runs/$run/step_012500.pt $suite --start $i --n 1 \
      --planner $pl --watcher $W --tag $tag "$@" > logs/e4_trace_${run}_${suite}_$i.log 2>&1
  echo "$(date +%H:%M) $(ls results/${run}_step_012500__${suite}__awake_*${tag}.json)"
}
PC=plan3_c0,plan3_c1,plan3_c2
# «подними и держи 4 с», «нажми и держи 4,2 с», «нажми три раза через 2,7 с»
trace tl3_a $PC mholdt5 22
$SH replay results/tl3_a_step_012500__mholdt5__awake_self_smoke_trace_s22.json 22 tl3_a_hold_lift \
    --at "2,grasp,lift,(lift+lower)//2,lower-3,lower+25,end" | grep -v -i warn
trace tl3_a $PC mholdt5 16
$SH replay results/tl3_a_step_012500__mholdt5__awake_self_smoke_trace_s16.json 16 tl3_a_hold_press \
    --at "2,touch-6,touch+1,(touch+release)//2,release-1,release+8,end" | grep -v -i warn
trace tl3_a $PC mrept5 62
$SH replay results/tl3_a_step_012500__mrept5__awake_self_smoke_trace_s62.json 62 tl3_a_repeat \
    --at "cmd+2,touch1-8,touch1,touch1+14,touch2,touch2+14,touch3,end" | grep -v -i warn
echo "$(date +%H:%M) снимки готовы"
