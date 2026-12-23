#!/bin/sh
# The model server for section four: Ollama in an ra- container on an INTERNAL docker network.
# No -p: nothing is published on this host. --internal: nothing on ra-net reaches the internet.
if ! docker network inspect ra-net > /dev/null 2>&1 ; then
  docker network create --internal ra-net > /dev/null
fi
docker run -d --name ra-ollama --network ra-net \
  -v ra-ollama-models:/root/.ollama ollama/ollama:latest > /dev/null
docker network inspect ra-net --format 'network {{.Name}}  internal={{.Internal}}'
docker ps --filter name=^ra-ollama --format 'container {{.Names}}  {{.Image}}  ports=[{{.Ports}}]'
