THE BENCH - one machine, and the rules that keep its numbers honest

 root       ~/ra            everything this course builds lives under it
 venv       ~/ra/venv       CPU PyTorch + transformers, pinned (next lecture)
 HF cache   ~/ra/hf         downloaded models and datasets
 artefact   ~/ra/archlab/   git repo: bench.py, one module per architecture,
                            results.md - opened in the lecture after next
 names      every container this course starts is called ra-something

 house rules
   one model over 1 GiB loaded at a time
   torch threads printed next to every timing
   GPU-only kernels are named as such and taught with the PyTorch path
   a paper's number keeps its paper, its year and its hardware
