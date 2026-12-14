#!/bin/bash
# Runs every check of the toy experiment. Usage: ./run_eval.sh  (from this folder, after training)
PY="env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-proto/bin/python -W ignore"
MAIN=seen,holes_N,x2,rate_fast,rate_slow,hit_only,pausable
mkdir -p logs
$PY tl.py eval --name oracle --suites $MAIN,wait_600,hold_600,wait_3600 > logs/eval_oracle.log 2>&1 &
$PY tl.py eval --name oracle --suites pausable --pause > logs/eval_oracle_pause.log 2>&1 &
for v in ours chunk raw none; do
  ( $PY tl.py eval --name $v --suites $MAIN > logs/eval_$v.log 2>&1
    $PY tl.py eval --name $v --suites pausable --pause > logs/eval_${v}_pause.log 2>&1 ) &
done
( $PY tl.py eval --name ext --fire --suites $MAIN > logs/eval_ext.log 2>&1
  $PY tl.py eval --name ext --fire --suites pausable --pause > logs/eval_ext_pause.log 2>&1 ) &
wait
# long waits: with and without sleep
$PY tl.py eval --name ours --suites wait_600,hold_600,wait_3600 > logs/eval_ours_long.log 2>&1 &
$PY tl.py eval --name ours --sleep --suites seen,wait_600,hold_600,wait_3600 > logs/eval_ours_long_sleep.log 2>&1 &
# planner: binding accuracy and closed loop on instruction combinations never seen in training
for v in plan_sup plan_nosup; do
  ( $PY tl.py bind --name $v > logs/bind_$v.log 2>&1
    $PY tl.py eval --name $v --suites seen,x2 > logs/eval_$v.log 2>&1
    $PY tl.py eval --name $v --split heldout --suites seen,x2 > logs/eval_${v}_heldout.log 2>&1 ) &
done
wait
$PY summarize.py
