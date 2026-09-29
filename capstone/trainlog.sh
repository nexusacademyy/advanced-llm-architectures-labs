#!/bin/sh
# capstone/trainlog.sh - each checkpoint's training log: threads, seed and wall-clock time
for f in checkpoints/*.log; do
  printf '%-26s %s   %s\n' "$f" "$(head -n 1 $f | grep -oE 'threads [0-9]+  seed [0-9]+')" \
    "$(grep -oE 'in [0-9.]+ s' $f)"
done
