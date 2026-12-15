#!/usr/bin/env bash
# Сбор демонстраций скриптовым решателем: ./collect.sh <набор> <папка> [эпизодов на процесс]; 8 процессов.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
R="env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-sim/bin/python -W ignore"
SUITE=${1:-train}; OUT=${2:-data/raw_train}; PER=${3:-50}
mkdir -p "$OUT" logs
for p in 0 1 2 3 4 5 6 7; do
  $R sim.py collect --suite "$SUITE" --n "$PER" --start $((p * PER)) --out "$OUT" > "logs/collect_${SUITE}_$p.log" 2>&1 &
done
wait
tail -q -n 2 logs/collect_${SUITE}_*.log | grep "{"
du -sh "$OUT"; ls "$OUT" | grep -c "ep_"
