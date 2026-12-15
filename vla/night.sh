#!/usr/bin/env bash
# Проверка вариантов из очереди обучения по мере готовности, затем обучение и проверка
# внешнего таймера на задаче с переменной высотой. Запуск: ./night.sh
cd "$(dirname "$0")"

# ждёт итоговую контрольную точку прогона; возвращает ошибку, если обучение кончилось без неё
wait_ckpt() {
  until [ -f "runs/$1/step_010000.pt" ]; do
    grep -q "^exit=" "logs/train_$1.log" 2>/dev/null && { sleep 20; [ -f "runs/$1/step_010000.pt" ] || return 1; }
    sleep 60
  done
  sleep 30
}
# одна проверка; общий замок не даёт двум проверкам занять видеокарту одновременно
ev() { flock logs/.eval.lock ./run_eval.sh "$@" >> "logs/eval_$NAME.log" 2>&1; }

for NAME in ours_t ext chunk raw; do
  wait_ckpt "$NAME" || { echo "$NAME: обучение не дало итоговой модели"; continue; }
  c=runs/$NAME/step_010000.pt
  ev "$c" seen --n 96
  ev "$c" holes --n 96
  ev "$c" x2 --n 48
  if [ "$NAME" = ours_t ]; then
    ev "$c" seen --n 96 --sleep 1
    ev "$c" w600 --n 24 --sleep 1
  fi
  echo "exit=0" >> "logs/eval_$NAME.log"
  echo "$NAME: проверено"
done

# Обученный внешний таймер на задаче с переменной высотой. Упреждение 15 шагов —
# лучшее фиксированное значение по длительностям опускания в собранных данных.
while pgrep -f "[t]rain.py" > /dev/null; do sleep 30; done
export CHRONO_EXT_LEAD=15
./run_train.sh ext_v ext --data data/raw_vtrain --steps 10000 --batch 32 --save_every 2500
NAME=ext_v
if [ -f runs/ext_v/step_010000.pt ]; then
  ev runs/ext_v/step_010000.pt vseen --n 96
  ev runs/ext_v/step_010000.pt vholes --n 96
  echo "exit=0" >> logs/eval_ext_v.log
  echo "ext_v: проверено"
else
  echo "ext_v: обучение не дало итоговой модели"
fi
python3 summarize.py
