#!/bin/sh
# What the server holds: size, context window, quantisation, and each model's licence.
docker exec ra-ollama ollama show qwen2.5-coder:7b | sed -n '2,7p'
for m in 1.5b 7b ; do
  printf 'licence qwen2.5-coder:%-5s ' $m
  docker exec ra-ollama ollama show qwen2.5-coder:$m --license | sed -n '2,3p' | xargs
done
