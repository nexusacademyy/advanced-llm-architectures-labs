#!/bin/sh
# Like repl.sh, but the image carries the official rlms library. Its `local` REPL runs exec()
# inside THIS process, so the process is a throwaway container. NET=ra-net reaches the server.
exec docker run --rm --network "${NET:-none}" --user "$(id -u):$(id -g)" \
  --memory 3g --cpus 2 -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
  -v "$PWD":/w -w /w ra-rlms:0.1.3 python "$@"
