#!/bin/bash
# usage: train_nearshore.sh <run_name> [extra args]   (server; run inside tmux; resumable)
T=${PORTSAR_SCRATCH:?set PORTSAR_SCRATCH to a scratch directory}
MM="$T/bin/micromamba run -r $T/mamba -n ps"
RUN=$1; shift
cd $T/code
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=src nice -n 10 $MM python -u -m portsar.train.nearshore train \
  --labels $T/data/labels/lalb_ais_labels.parquet --chipdir $T/data/chips/lalb \
  --zones $T/data/zones/lalb_zones_v3.tif --out $T/ckpt/$RUN "$@"
echo EXIT $?
