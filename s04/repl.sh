#!/bin/sh
# Run Python from archlab/ in a throwaway container: model-written code never runs on the host.
# NET=none (default) cuts the network entirely; NET=ra-net reaches only the ra- model server.
exec docker run --rm --network "${NET:-none}" --user "$(id -u):$(id -g)" \
  --memory 2g --cpus 2 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD":/w -w /w mirror.gcr.io/library/python:3.12-slim python "$@"
