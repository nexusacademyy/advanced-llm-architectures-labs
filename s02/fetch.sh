#!/bin/sh
# Fetch the corpus at a pinned revision, and prove it is the file we meant.
REPO=roneneldan/TinyStories
REV=f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
FILE=TinyStoriesV2-GPT4-valid.txt
PIN=6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d
curl --version | head -n 1 | cut -d' ' -f1-2
LIC=$(curl -s https://huggingface.co/api/datasets/$REPO/revision/$REV | grep -o '"license:[^"]*"')
echo "dataset:   $REPO   licence tag $LIC"
echo "revision:  $REV"
mkdir -p ~/ra/data
curl -sL -o ~/ra/data/$FILE https://huggingface.co/datasets/$REPO/resolve/$REV/$FILE
echo "curl exit: $?"
wc -c ~/ra/data/$FILE
SUM=$(sha256sum ~/ra/data/$FILE | cut -d' ' -f1)
if [ "$SUM" = "$PIN" ]; then echo "sha256:    $SUM  matches the pin"
else echo "sha256:    $SUM  DOES NOT MATCH"; fi
