#!/usr/bin/env bash
# Сбор демонстраций шага 1б (эпизоды со списком намерений): ./collect_m.sh <набор> <папка> [эпизодов на процесс]
# 8 процессов; в запись идут эпизоды, где все намерения выполнены с ошибкой момента не больше 0,05 с.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
R="env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-sim/bin/python -W ignore"
SUITE=${1:-mtrain}; OUT=${2:-data/raw_mtrain}; PER=${3:-200}
mkdir -p "$OUT" logs
for p in 0 1 2 3 4 5 6 7; do
  $R sim.py collect --suite "$SUITE" --n "$PER" --start $((p * PER)) --out "$OUT" --keep_err 0.05 > "logs/collect_${SUITE}_$p.log" 2>&1 &
done
wait
grep -h "^{" logs/collect_${SUITE}_*.log
du -sh "$OUT"; echo "собрано $(ls "$OUT" | grep -c ep_)"; touch "$OUT/.done"
