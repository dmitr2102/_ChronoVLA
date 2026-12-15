#!/usr/bin/env bash
# Очередь обучений с одним расписанием. Ждёт, пока освободится видеокарта, затем обучает по порядку.
# Строки: <имя> <вариант> <папка с демонстрациями>
cd "$(dirname "$0")"
steps=${1:-10000}
while pgrep -f "[t]rain.py --name" > /dev/null; do sleep 20; done
while read -r name variant data; do
  [ -z "$name" ] && continue
  [ -f "runs/$name/step_$(printf %06d "$steps").pt" ] && continue
  ./run_train.sh "$name" "$variant" --data "$data" --steps "$steps" --batch 32 --save_every 2500
done <<'LIST'
none none data/raw_train
ours_v ours data/raw_vtrain
ours_t ours data/raw_train
ext ext data/raw_train
chunk chunk data/raw_train
raw raw data/raw_train
LIST
