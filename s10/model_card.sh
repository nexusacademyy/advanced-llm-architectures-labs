#!/bin/sh
# the model server this lab talks to, and the model's own card, read from the server
docker ps --filter name=^ra- --format 'container {{.Names}}  {{.Image}}  ports=[{{.Ports}}]'
docker exec ra-ollama ollama --version
docker exec ra-ollama ollama show qwen2.5-coder:7b | sed -n '2,7p'
docker exec ra-ollama ollama show qwen2.5-coder:7b --license | sed -n '1,2p' | sed 's/^ *//'
