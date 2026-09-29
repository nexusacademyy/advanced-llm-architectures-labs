# Architecture selection report - archlab capstone

## 1 Question
which architecture should a small character model on this bench use?
Bench: 8 threads, torch 2.14.0+cpu, no GPU (see BENCH.md)

## 2 Method, checked
[x] same data: 9 checkpoints on corpus 6874bae9a4c1
[x] same budget: 1000 steps, batch 32 x 256
[x] params matched: largest difference 0.49 % (tolerance 1 %)
[x] three seeds per candidate: 1337, 1, 2
[x] warm-up excluded, 3 repeats, spread shown
[x] threads printed and equal: 8
[x] results table holds only this bench's three rows, no paper number

## 3 Results
| architecture | val bpc, 3 seeds | s/step | tok/s | RSS | threads |
|---|---|---|---|---|---|
| attn | 1.471 (1.469-1.473) | 0.705 (0.677-0.731) | 11,621 | 1,200 MiB | 8 |
| swa16 | 1.417 (1.411-1.422) | 0.733 (0.697-0.779) | 11,179 | 1,201 MiB | 8 |
| hybrid | 1.131 (1.127-1.134) | 1.044 (0.987-1.051) | 7,847 | 2,462 MiB | 8 |
Rule: overlapping seed ranges = too close to call (see compare.py)
  swa16 vs attn: -0.054 bpc, separated
  hybrid vs attn: -0.340 bpc, separated
  hybrid vs swa16: -0.286 bpc, separated

## 4 Decision
Recommended for this task at this size: hybrid.
  quality  0.286 bpc below swa16, the next best; seed ranges clear of every other candidate
  cost     1.42 x the s/step of swa16 (spreads separated), 2.05 x its peak RSS
Choose swa16 instead when training time or memory on this CPU is the binding constraint.
Do not choose attn: swa16 is no slower and no larger under the rules, and better on quality.

## 5 Other evidence on this bench, not this task
MQAR recall at 8 pairs, small probe models (logs/recall-eval.txt, section seven):
  attn    100.0%
  hybrid  99.9%
  swa16   not measured

## 6 Limits - untested beyond
About 1.9M parameters, 1000 steps, one character corpus, one 8-core CPU.
No GPU kernels were used. A paper's number never enters this report's table.

## 7 What would change the decision
A longer context, a larger model or budget, or a GPU: re-run this harness first.
