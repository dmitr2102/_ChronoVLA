#!/usr/bin/env bash
# Вмешательство в линию времени (METHOD.md, разд. 9, п. 1; ROADMAP, этап 0). Новых обучений нет.
# Веса plan, набор dseen, 96 эпизодов, без сна, линия времени от симулятора (--mode oracle), текст и картинки прежние:
#   повтор без вмешательства; сдвиг намерения на ±2 с; намерение стёрто; событием записана другая лампа.
# Веса role, набор rseen: на линии времени записана роль, отличная от роли в тексте.
# Разбор: python3 interv.py
set -uo pipefail
cd "$(dirname "$0")"
ev() { flock logs/.eval.lock ./run_eval.sh "$@" >> logs/eval_interv.log 2>&1; }
P=runs/plan/step_010000.pt
R=runs/role/step_010000.pt
ev $P dseen --n 96 --mode oracle --tag _rerun
ev $P dseen --n 96 --mode oracle --shift 2 --tag _shift+2
ev $P dseen --n 96 --mode oracle --shift -2 --tag _shift-2
ev $P dseen --n 96 --mode oracle --erase 1 --tag _erase
ev $P dseen --n 96 --mode oracle --swap 1 --tag _swap
for r in place pick start; do
  ev $R rseen --n 96 --mode oracle --force_role $r --tag _force_$r
done
echo "exit=0" >> logs/eval_interv.log
echo "interv: готово"
