#!/bin/sh
# Memory and disk: weights, activations and the KV cache all live in RAM here.
free -h
echo ""
df -h /home | awk 'NR==1 || $6=="/"'
