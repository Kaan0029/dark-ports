#!/bin/bash
# usage: infer_nearshore.sh <run_name> [splits=val,test]  (server; inside tmux)
T=${PORTSAR_SCRATCH:?set PORTSAR_SCRATCH to a scratch directory}
MM="$T/bin/micromamba run -r $T/mamba -n ps"
RUN=$1; SPLITS=${2:-val,test}
cd $T/code
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=src nice -n 10 $MM python -u -m portsar.train.nearshore infer \
  --ckpt $T/ckpt/$RUN/best.pt --chipdir $T/data/chips/lalb \
  --passes-file $T/data/labels/lalb_ais_labels_passes.parquet --splits $SPLITS \
  --outdir $T/data/det/nearshore/$RUN
echo EXIT $?
