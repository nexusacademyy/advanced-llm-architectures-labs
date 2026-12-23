# Advanced LLM Architectures - lab files

Companion files for the Udemy course **Recursive Language Models and Advanced LLM Architectures**
by NEXUS ACADEMY.

Every script the labs run is here, exactly as it ran on screen. In the videos this folder is the
lab working directory, `~/ra`.

## Get started

```sh
cd ~
git clone https://github.com/nexusacademyy/advanced-llm-architectures-labs.git ra
cd ~/ra
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
python s01/smoke.py
```

Keep it at `~/ra`: a few scripts use that path, for example `s02/fetch.sh` saves the corpus to
`~/ra/data`. No Git? Use **Code > Download ZIP** on the GitHub page, unzip it into your home
folder and rename the folder to `ra`.

The bench in the course is a Linux machine with 8 CPU cores and no GPU. Everything runs on CPU.
`requirements.txt` pins the exact versions the labs used (CPU build of PyTorch).

Later sections add a few tools on top of `requirements.txt`, with the same pins as the videos:

- Section 4 (RLM labs) runs a local model in Docker with the official `ollama/ollama` image
  (`s04/serve.sh`), and the `rlms` library in its own container built from `s04/Dockerfile.rlms`.
- Section 10 (RAG labs): `pip install sentence-transformers==6.1.0 faiss-cpu==1.15.1`
  (also listed in `s10/pins.txt`).
- Section 11, lecture 105: `pip install "lm-eval[hf]==0.4.13"`.

## How the folder is used

- `sNN/` holds the lab files for Section NN. Labs run them from inside `archlab/`, for example
  `python ../s02/params.py`, or copy one in, for example `cp ../s02/train.py .`.
- `archlab/` is **your** results repository. You create it yourself in lecture 9
  ("Opening archlab/") with `git init`, and it grows one commit per lab, so every number in it is
  one you measured. The instructor's finished one is on the `archlab` branch (see below).
- Datasets and models are downloaded by the labs (for example `s02/fetch.sh` fetches TinyStories
  and checks its SHA-256). Checkpoints are produced by the training labs; they are not shipped.

## Long runs

Some labs show the result of a full 1000-step training run that was trained before recording,
because one run takes between about 10 minutes and an hour on the 8-core bench. To reproduce
them, run the trainer from inside `archlab/` once that section's lab has copied it in:

```sh
python train.py                  # the Section 2 baseline -> checkpoints/attn.pt
python train.py --arch looped    # later sections: looped, swa16, swa64, linear, ssm, hybrid, moe
```

Each run writes `checkpoints/<name>.pt` and a `.log` next to it. `bench.py` refuses a checkpoint
that did not train for exactly 1000 steps on the pinned corpus, so every compared row is fair.

## The finished archlab (reference)

The `archlab` branch of this repository is the instructor's finished results repository from the
course: 48 commits, one per lab, ending with the capstone report. Document D10 quotes its final
`results.md`.

```sh
git clone -b archlab https://github.com/nexusacademyy/advanced-llm-architectures-labs.git archlab-reference
cd archlab-reference && git log --oneline
```

Use it to compare with your own `archlab/`, or to see exactly what a lab committed
(`git show <commit>`). `logs/` holds the bench outputs the results table was built from.
Checkpoints are not in it; its `.gitignore` leaves them out. Expect small differences from your
own numbers on different hardware.

`reference/stride.txt` is the strided-evaluation log quoted in D02, section 4.2.

## What is in each folder

| Folder | Section | Files |
|---|---|---|
| `s01/` | The Architecture Landscape and Your Bench | 12 |
| `s02/` | A Transformer Baseline You Built Yourself | 33 |
| `s03/` | Recursive Neural Networks — From Trees to Looped Depth | 17 |
| `s04/` | Recursive Language Models (RLM) | 18 |
| `s05/` | Efficient Attention and Linear Transformers | 15 |
| `s06/` | State Space Models — S4 and Mamba | 19 |
| `s07/` | Hybrids and Modern Linear Recurrences | 9 |
| `s08/` | Mixture of Experts | 16 |
| `s09/` | Memory-Augmented Networks and the KV Cache | 19 |
| `s10/` | RAG Patterns That Work in Production | 38 |
| `s11/` | Benchmarking and Evaluating New Architectures | 10 |
| `s12/` | Decisions, Trade-Offs and the Capstone | 9 |

## Lab by lab

Lecture numbers match the course curriculum on Udemy.

| Lecture | Lab | Files used on screen |
|---|---|---|
| 7 | The Bench: 8 CPUs, No GPU — Measuring What This Machine Can Do | `s01/host.sh`, `s01/cpu.sh`, `s01/mem.sh`, `s01/gpu.sh`, `s01/fits.py`, `s01/bench.md` |
| 8 | Building the Lab Environment: CPU PyTorch, Transformers, Pinned Versions | `s01/smoke.py` |
| 9 | Opening archlab/: The Course Repository and Its Empty Results Table | `s01/README.md`, `s01/results.md`, `s01/gitignore`, `s01/fingerprint.py` |
| 12 | Data and Tokenisation: A Character-Level Corpus and Its Train/Val Split | `s02/fetch.sh`, `s02/data.py`, `s02/vocab.py` |
| 13 | Self-Attention From Scratch in PyTorch, Checked Against the Built-In SDPA | `s02/attn_a.py`, `s02/tiny_attn.py`, `s02/scale.py`, `s02/shapes.py`, `s02/check_sdpa.py`, `s02/check_grad.py` +1 more |
| 14 | A Tiny Decoder-Only Transformer: Blocks, Norms, Residuals, Causal Mask | `s02/attn_full.py`, `s02/params.py`, `s02/first_loss.py`, `s02/grad_check.py`, `s02/causal_check.py`, `s02/ctx_limit.py` +1 more |
| 15 | Training It on CPU: Loss Curves, Steps per Second and Where the Time Goes | `s02/train.py`, `s02/profile_step.py`, `s02/threads.py`, `s02/curve.py`, `s02/sample1.py` |
| 16 | Loss, Perplexity and Bits per Character — Computed, Not Quoted | `s02/metrics.py`, `s02/eval0.py`, `s02/eval1.py`, `s02/perword.py`, `s02/zipbpc.py`, `s02/stride.py` +1 more |
| 17 | The Bench Harness: One Tool for Speed, Memory and Quality Across Models | `s02/bench.py`, `s02/rss_parts.py` |
| 18 | Sampling From the Baseline and Recording Its Row in the Results Table | `s02/sample.py`, `s02/words.py` |
| 23 | A Recursive Network Over Binary Trees in PyTorch, Step by Step | `s03/exprs.py`, `s03/trees.py`, `s03/recursive_a.py`, `s03/compose.py`, `s03/share.py`, `s03/batchcheck.py` +1 more |
| 24 | Tree-LSTM on Tiny Arithmetic Expressions: Training and Checking Answers | `s03/recursive_full.py`, `s03/lstm_params.py`, `s03/bydepth.py`, `s03/check.py` |
| 28 | A Weight-Tied Looped Transformer vs the Baseline at Equal Parameters | `s03/looped.py`, `s03/loop_params.py`, `s03/train.py`, `s03/bench.py`, `s03/curves.py`, `s03/loops_eval.py` |
| 35 | A Minimal RLM Loop by Hand: Root Model, Python REPL, llm_query and FINAL | `s04/rlm_min.py`, `s04/repl.sh`, `s04/test_rlm_min.py` |
| 36 | Serving a Local Model for the Loop: Ollama's OpenAI-Compatible Endpoint | `s04/serve.sh`, `s04/ping.py`, `s04/outside.py`, `s04/models.sh` |
| 37 | Running the Hand-Built RLM on a Needle Task and Reading the Full Trace | `s04/needle.py`, `s04/run_needle.py`, `s04/show_meta.py` |
| 38 | The Official rlms Library on a Local Model, and Why a Small Root Fails | `s04/Dockerfile.rlms`, `s04/rlms.sh`, `s04/rlms_info.py`, `s04/run_rlms.py` |
| 39 | Aggregating a Long Document: Chunked Sub-Calls vs One Long Prompt | `s04/tickets.py`, `s04/agg.py`, `s04/onepass.py`, `s04/chunked.py` |
| 46 | Sliding-Window Attention on the Baseline: Memory and Quality vs Window | `s05/swa.py`, `s05/band.py`, `s05/bench_a.py`, `s05/swa_check.py`, `s05/swa_mem.py`, `s05/bydist.py` |
| 47 | A Linear-Attention Layer From Scratch and Its Recurrent Form | `s05/linear_attn.py`, `s05/lin_check.py`, `s05/bench.py`, `s05/lin_gen.py` |
| 48 | Timing Attention on CPU: Length Sweeps, Math vs Flash Backend in PyTorch | `s05/sdpa_info.py`, `s05/time_attn.py`, `s05/mem_attn.py`, `s05/threads_attn.py`, `s05/model_sdpa.py` |
| 55 | A Selective SSM Layer From Scratch: Discretise, Scan, Gate | `s06/ssm_a.py`, `s06/disc_demo.py`, `s06/scan_demo.py`, `s06/shapes.py`, `s06/causal_check.py`, `s06/seq_cost.py` |
| 56 | Sequential vs Chunked Scan on CPU: Speed, and Keeping the Numbers Stable | `s06/ssm.py`, `s06/naive_nan.py`, `s06/stable_check.py`, `s06/scan_speed.py`, `s06/chunk_sweep.py` |
| 57 | Training a Tiny Mamba-Style Model and Adding Its Row to the Results Table | `s06/bench.py`, `s06/select_trained.py`, `s06/bydist.py` |
| 58 | Pretrained Mamba-130m vs Pythia-160m on CPU: Same Data and Tokenizer | `s06/pt_meta.py`, `s06/pt_tok.py`, `s06/pt_quality.py`, `s06/pt_speed.py` |
| 65 | Associative Recall: The Task That Separates Attention From Pure SSMs | `s07/recall_a.py`, `s07/show_task.py`, `s07/recall_params.py`, `s07/recall_eval.py` |
| 66 | A Hybrid Model: SSM Layers Plus One Attention Layer, Trained and Compared | `s07/hybrid.py`, `s07/bench.py`, `s07/hybrid_check.py`, `s07/recall.py`, `s07/recall_eval.py`, `s07/bydist.py` |
| 72 | An MoE Feed-Forward Layer From Scratch: Router, Top-2 and Weighted Combine | `s08/moe.py`, `s08/route_demo.py`, `s08/combine_check.py`, `s08/moe_check.py`, `s08/layer_time.py` |
| 73 | Training the MoE and Watching Expert Load With and Without Balance Loss | `s08/train.py`, `s08/bench.py`, `s08/load_table.py` |
| 74 | Collapse on Purpose: What an Unbalanced Router Looks Like in the Logs | `s08/tilt_demo.py`, `s08/load_table.py` |
| 75 | A Real MoE on CPU: Granite 3.1 1B-A400M Router Choices Token by Token | `s08/gr_meta.py`, `s08/gr_router.py`, `s08/gr_trace.py`, `s08/gr_tokens.py`, `s08/gr_load.py`, `s08/gr_same.py` |
| 81 | A Content-Addressed Memory Module Trained on Associative Recall | `s09/memory.py`, `s09/assoc.py`, `s09/task.py`, `s09/slots.py` |
| 82 | The KV Cache Measured: With and Without It, and Its Size Formula | `s09/kv_config.py`, `s09/kv_proj.py`, `s09/kv_inspect.py`, `s09/kv_gen.py`, `s09/kv_sizes.py` |
| 83 | Cache Management in transformers: Dynamic, Static, Quantized, Cropping | `s09/cm_dynamic.py`, `s09/cm_src.py`, `s09/cm_static.py`, `s09/cm_crop.py`, `s09/cm_quant.py` |
| 85 | Sliding Window Plus Sinks: Keeping Generation Stable Past the Window | `s09/sinks.py`, `s09/sink_attn.py`, `s09/sink_ppl.py`, `s09/sink_gen.py`, `s09/kv_config.py` |
| 89 | Chunking Strategies on One Corpus: Fixed, Recursive, Sentence-Aware | `s10/corpus.py`, `s10/peek.py`, `s10/chunkers.py`, `s10/chunk_compare.py`, `s10/show_cut.py` |
| 90 | Embeddings on CPU: Choosing a Small Model, Encoding, Checking Its Licence | `s10/pins.txt`, `s10/card.py`, `s10/tok_len.py`, `s10/embed.py`, `s10/enc_speed.py`, `s10/sanity.py` |
| 91 | Vector Indexes With FAISS: Flat vs HNSW vs IVF, Recall and Latency | `s10/index_bench.py`, `s10/miss.py`, `s10/scale.py` |
| 92 | BM25 Plus Dense: Hybrid Search With Reciprocal Rank Fusion | `s10/bm25.py`, `s10/search.py`, `s10/questions.py`, `s10/questions.tsv`, `s10/hybrid_eval.py`, `s10/why.py` |
| 93 | Re-Ranking With a Cross-Encoder: What It Adds, What It Costs | `s10/ce_card.py`, `s10/rerank.py`, `s10/ce_show.py`, `s10/rerank_eval.py`, `s10/ce_cost.py` |
| 94 | Retrieval Evaluation: A Labelled Set Scored With Recall@k, MRR and nDCG | `s10/labels.py`, `s10/metrics.py`, `s10/metrics_demo.py`, `s10/evaluate.py`, `s10/audit.py` |
| 95 | End-to-End Local RAG: Answers With Citations and a Faithfulness Check | `s10/model_card.sh`, `s10/answer.py`, `s10/faith.py`, `s10/answer_eval.py` |
| 97 | RAG vs RLM vs Long Prompt on the Same Question Set | `s10/rlm_arm.py` |
| 102 | Throughput, Time-to-First-Token and Memory on CPU: Warm-Up and Spread | `s11/common.py`, `s11/speed.py`, `s11/meta.py` |
| 103 | Long-Context Tests: Needle Sweeps and Position Effects on a Small Model | `s11/needle.py`, `s11/held.py` |
| 104 | Synthetic Probes: Selective Copying, Induction Heads, Multi-Query Recall | `s11/probes.py`, `s11/show.py` |
| 105 | lm-evaluation-harness on CPU: One Small Task, Two Architectures | `s11/lme.sh`, `s11/lme_show.py`, `s11/lme_card.py` |
| 111 | Capstone Part 1: One Task, Three Architectures, One Harness | `s12/TASK.md`, `s12/candidates.py`, `s12/inventory.py`, `s12/train.py` |
| 112 | Capstone Part 2: Running the Comparison and Reading the Spread | `s12/quality.py`, `s12/compare.py`, `s12/trainlog.sh` |
| 113 | Capstone Part 3: Writing the Architecture Selection Report From Results | `s12/report.py`, `s12/margin.py` |

## Found a problem?

Open an issue on this repository, or ask in the course Q&A. Please include the lecture number and the
full output of the command that failed.

## Licence

MIT, see `LICENSE`. Datasets and models the labs download keep their own licences.
