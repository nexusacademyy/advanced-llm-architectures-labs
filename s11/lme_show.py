"""lme_show.py DIR - one line per model from the results files lm-eval wrote under DIR (newest per model)."""
import json, sys
from pathlib import Path

runs = {}
for f in sorted(Path(sys.argv[1]).glob("*/results_*.json")):
    d = json.loads(f.read_text())
    runs[d["model_name"]] = d
print(f"  {'model':28s} {'params':>7s} {'docs':>5s}  {'acc':>15s}  {'perplexity':>15s}  {'eval time':>9s}")
for name, d in runs.items():
    r = d["results"]["lambada_openai"]
    n = d["n-samples"]["lambada_openai"]["effective"]
    p = d["config"]["model_num_parameters"] / 1e6
    acc = f"{100 * r['acc,none']:.1f} % +- {100 * r['acc_stderr,none']:.1f}"
    ppl = f"{r['perplexity,none']:.2f} +- {r['perplexity_stderr,none']:.2f}"
    t = float(d["total_evaluation_time_seconds"])
    print(f"  {name:28s} {p:6.1f}M {n:5d}  {acc:>15s}  {ppl:>15s}  {t:7.0f} s")
d = next(iter(runs.values()))
print(f"  lm-eval {d['lm_eval_version']}, transformers {d['transformers_version']}, "
      f"batch {d['config']['batch_size']}, device {d['config']['device']}, limit {d['config']['limit']}")
