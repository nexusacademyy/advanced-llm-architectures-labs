# results - one row per architecture, measured by bench.py on the machine in BENCH.md

| architecture | params | s/step | tok/s | RSS | val bpc | notes |
|---|---|---|---|---|---|---|
| attn | 1.86M | 0.719 (0.680-0.727) | 11,387 | 1,269 MiB | 1.471 | 8 threads, 1000 steps |
| looped | 1.86M | 1.756 (1.730-1.861) | 4,665 | 1,694 MiB | 1.420 | 8 threads, 1000 steps |
| swa16 | 1.86M | 0.691 (0.680-0.698) | 11,852 | 1,216 MiB | 1.422 | 8 threads, 1000 steps |
| swa64 | 1.86M | 0.716 (0.673-0.731) | 11,448 | 1,204 MiB | 1.440 | 8 threads, 1000 steps |
| linear | 1.86M | 0.763 (0.761-0.770) | 10,738 | 1,246 MiB | 1.656 | 8 threads, 1000 steps |
| ssm | 1.88M | 0.963 (0.886-0.971) | 8,503 | 2,673 MiB | 1.127 | 8 threads, 1000 steps |
| hybrid | 1.87M | 0.977 (0.967-0.997) | 8,386 | 2,433 MiB | 1.134 | 8 threads, 1000 steps |
| moe | 5.42M | 0.801 (0.770-0.829) | 10,226 | 1,419 MiB | 1.380 | 8 threads, 1000 steps, 1.87M active |
