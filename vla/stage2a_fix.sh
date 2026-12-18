#!/usr/bin/env bash
# Повтор двух проверок очереди stage2a.sh, упавших из-за ошибки в eval3.expected (сдвиг записи, которой в эпизоде
# нет: удержание без срока). Файлов результата от упавших проверок не было; журналы — logs/e4_mhold_sh?_crash.log.
cd "$(dirname "$0")"
C=runs/tl3_a/step_012500.pt
P=plan3_c0,plan3_c1,plan3_c2
W=runs/watch_m/watcher.pt
ev() { local tag=$1; shift; flock logs/.eval.lock ./run_eval3.sh "$@" --planner $P --watcher $W > "logs/e4_$tag.log" 2>&1
       echo "$(date +%H:%M) $tag: $(tail -1 logs/e4_$tag.log | cut -c1-90)"; }
ev mhold_shp $C mhold --n 96 --shift 1:2  --tag _shift1p2
ev mhold_shm $C mhold --n 96 --shift 1:-1 --tag _shift1m1
echo "$(date +%H:%M) stage2a_fix: готово"
