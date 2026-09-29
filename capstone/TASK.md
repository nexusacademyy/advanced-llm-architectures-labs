# Capstone - one task, three candidates, one harness

Question  which architecture should a small character model on this bench use?
Task      next-character prediction on the shared corpus (data.py, pinned sha256)
Quality   val bits per character from metrics.py: first 262,144 val chars, windows of 256
Budget    1000 training steps, batch 32 x 256, the same schedule for every run
Seeds     1337, 1 and 2 for every candidate; quality is reported as mean and range
Speed     bench.py: 5 warm-up steps excluded, 3 repeats of 10 steps, median and spread
Memory    peak RSS of the bench.py process; threads printed next to every timing
Rule      if two candidates' seed ranges overlap, the gap is too close to call
Rule      speed: overlapping s/step spreads are a tie; memory: within 5 % is a tie

Candidates
  attn    full causal attention, the section two baseline
  swa16   sliding-window attention, window 16 (section five)
  hybrid  six selective SSM layers and one attention layer (section seven)
