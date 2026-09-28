# archlab - architectures measured on one CPU bench

One harness, one table. Every architecture in this course arrives here as a
module and leaves exactly one row in results.md, measured by bench.py.

## Rules of fair measurement
1. Same data and the same train/validation split for every row.
2. Same tokenizer, or bits per character - never perplexity across tokenizers.
3. Parameter counts matched within a stated tolerance.
4. Same number of training steps for rows that are compared.
5. Warm-up steps excluded from every timing.
6. At least three repeats; the spread is reported, not only the mean.
7. Fixed seeds, written down.
8. Torch threads printed next to every number.
9. A paper's number keeps its paper, year and hardware - never in this table.

## Layout (files arrive section by section)
bench.py  attn.py  recursive.py  looped.py  linear_attn.py  ssm.py
hybrid.py  moe.py  memory.py  rlm_min.py  rag/
