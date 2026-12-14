#!/bin/bash
# Second iteration: long waits with the pointer-based sleep. Usage: ./run_eval2.sh
PY="env -u PYTHONPATH /home/dmitr2102/miniconda3/envs/chronovla-proto/bin/python -W ignore"
LONG=seen,wait_600,hold_600,wait_3600
for v in ptr sat aug; do
  ( $PY tl.py eval --name $v --sleep --suites $LONG > logs/eval2_${v}_sleep.log 2>&1 ) &
done
( $PY tl.py eval --name sat --suites seen,holes_N,x2,rate_fast,rate_slow2,rate_slow,hit_only,wait_600 > logs/eval2_sat_awake.log 2>&1 ) &
( $PY tl.py eval --name aug --suites x2,wait_600 > logs/eval2_aug_awake.log 2>&1 ) &
( $PY tl.py eval --name plan_sat --sleep --suites seen,long_any > logs/eval2_plan_sat.log 2>&1
  $PY tl.py eval --name plan_sat --sleep --split heldout --suites seen,long_any > logs/eval2_plan_sat_heldout.log 2>&1
  $PY tl.py bind --name plan_sat > logs/bind_plan_sat.log 2>&1 ) &
( $PY tl.py eval --name oracle --suites long_any,rate_slow2,wait_36000 > logs/eval2_oracle.log 2>&1 ) &
( $PY tl.py eval --name ours --suites rate_slow2 > logs/eval2_ours_rate.log 2>&1 ) &
wait
$PY tl.py eval --name sat --sleep --suites wait_36000 > logs/eval2_sat_10h.log 2>&1 &
$PY tl.py eval --name sat --sleep --pause --suites pausable > logs/eval2_sat_pause.log 2>&1 &
wait
$PY summarize.py seen wait_600 hold_600 wait_3600 wait_36000 long_any x2 rate_slow2 pausable
