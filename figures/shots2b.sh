#!/usr/bin/env bash
# Снимки для раздела 11: срыв удержания при незнакомой формулировке действия («maintain pressure on the top of the
# blue cube», группа test5) у модели tl3_b — на линии времени стоит запись «держать», разбор команды от симулятора.
#   (setsid nohup figures/shots2b.sh > vla/logs/shots2b.log 2>&1 &)
cd "$(dirname "$0")/../vla"
export PYTHONNOUSERSITE=1
SH="env -u PYTHONPATH $HOME/miniconda3/envs/chronovla-sim/bin/python -W ignore ../figures/shots.py"
f=results/tl3_b_step_012500__mholdh5__awake_oracle_smoke_trace_s44.json
[ -f "$f" ] || CHRONO_TRACE=1 flock logs/.eval.lock ./run_eval3.sh runs/tl3_b/step_012500.pt mholdh5 --start 44 --n 1 \
    --mode oracle --tag _smoke_trace_s44 > logs/e4_trace_tl3_b_mholdh5_44.log 2>&1
$SH replay $f 44 tl3_b_hold_press_unseen --at "2,touch1,release+4,(release+touch2)//2,touch2+2,touch2+16,end" | grep -v -i warn
echo "$(date +%H:%M) снимки готовы"
