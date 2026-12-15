#!/usr/bin/env bash
# Набор проверок одной модели: ./eval_set.sh <имя прогона> [префикс наборов: "" или v]
cd "$(dirname "$0")"
name=$1; p=${2:-}
c=runs/$name/step_010000.pt
{
./run_eval.sh $c ${p}seen --n 96
./run_eval.sh $c ${p}holes --n 96
./run_eval.sh $c ${p}seen --n 96 --sleep 1
./run_eval.sh $c ${p}x2 --n 48 --sleep 1
./run_eval.sh $c ${p}w600 --n 48 --sleep 1
./run_eval.sh $c ${p}w3600 --n 24 --sleep 1
./run_eval.sh $c ${p}x2 --n 48
} > logs/eval_$name.log 2>&1
echo "exit=$?" >> logs/eval_$name.log
