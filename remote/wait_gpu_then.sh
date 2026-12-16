#!/bin/bash
# usage: wait_gpu_then.sh <min_free_MiB> <cmd...>   waits until some GPU has >= min_free MiB free
# (checked twice 5 min apart to avoid racing other users), then runs cmd with GPU=<that index>.
MIN=$1; shift
while true; do
  g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v m=$MIN '$2>=m{print $1; exit}')
  if [ -n "$g" ]; then
    sleep 300
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    if [ "$f" -ge "$MIN" ]; then echo "$(date) GPU $g free $f MiB -> start"; GPU=$g "$@"; exit; fi
  fi
  sleep 300
done
