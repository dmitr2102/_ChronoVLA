#!/usr/bin/env bash
# Контроль к категории 3 (повтор): модель этапа 1 tl2_a, которая повтора в обучении не видела ни разу, с тем же
# исполнителем eval3.py и планировщиком plan3_c. Цепочку намерений, счёт нажатий и моменты ведёт код исполнителя;
# если tl2_a исполняет повтор так же, как tl3_a, значит, «периодичность» здесь — это код плюс умение категории 1
# («нажми к моменту»), а не новое умение модели. Удержание (вид «закончить») tl2_a исполнять не может: такого вида
# записи у неё нет.
#   (setsid nohup ./ctrl2a_cat1.sh > logs/ctrl2a_cat1.log 2>&1 &)
cd "$(dirname "$0")"
C=runs/tl2_a/step_010000.pt
for su in mrept5 mrep mreplamp; do
  flock logs/.eval.lock ./run_eval3.sh $C $su --n 96 --planner plan3_c0,plan3_c1,plan3_c2 --watcher runs/watch_m/watcher.pt > logs/e4_ctrl_tl2a_$su.log 2>&1
  echo "$(date +%H:%M) $su: $(tail -1 logs/e4_ctrl_tl2a_$su.log | cut -c1-90)"
done
echo "$(date +%H:%M) ctrl2a_cat1: готово"
