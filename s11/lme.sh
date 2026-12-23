#!/bin/sh
# lme.sh pythia|mamba [N] - lm-evaluation-harness, task lambada_openai, zero-shot, CPU, fp32, batch 8.
# N = --limit: only the first N documents - a smoke test, not a score. Shown: the harness's
# warnings, its config line and its result table (INFO lines and progress bars filtered out).
case "$1" in
  pythia) R=EleutherAI/pythia-160m ;;
  mamba)  R=state-spaces/mamba-130m-hf ;;
  *) echo "usage: lme.sh pythia|mamba [N]" ; exit 2 ;;
esac
lm_eval --model hf --model_args pretrained=$R,dtype=float32 \
  --tasks lambada_openai --device cpu --batch_size 8 ${2:+--limit $2} \
  --output_path logs/lme-live 2>&1 | tr '\r' '\n' \
  | grep -E 'WARNING|SHOULD NOT|falling back|^hf |^\|' \
  | sed 's/^.*\[transformers\]/[transformers]/' | fold -s -w 100
