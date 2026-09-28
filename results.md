# results - one row per architecture, measured by bench.py on the machine in BENCH.md

| architecture | params | s/step | tok/s | RSS | val bpc | notes |
|---|---|---|---|---|---|---|
| attn | 1.86M | 0.719 (0.680-0.727) | 11,387 | 1,269 MiB | 1.471 | 8 threads, 1000 steps |
| looped | 1.86M | 1.756 (1.730-1.861) | 4,665 | 1,694 MiB | 1.420 | 8 threads, 1000 steps |
