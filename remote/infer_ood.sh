#!/bin/bash
# usage: infer_ood.sh <run_name> <port>   nsA/nsB on a port without AIS (pre-holdout passes only)
T=${PORTSAR_SCRATCH:?set PORTSAR_SCRATCH to a scratch directory}
MM="$T/bin/micromamba run -r $T/mamba -n ps"
RUN=$1; PORT=$2
cd $T/code
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=src nice -n 10 $MM python -u -m portsar.train.nearshore infer \
  --ckpt $T/ckpt/$RUN/best.pt --chipdir $T/data/chips/$PORT \
  --passes-file $T/data/labels/${PORT}_pilot_passes.parquet --splits pilot \
  --outdir $T/data/det/nearshore_ood/${RUN}_$PORT
echo EXIT $?
