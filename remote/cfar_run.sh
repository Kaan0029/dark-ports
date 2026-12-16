#!/bin/bash
# usage: cfar_run.sh <port> <zones_tif> <out_parquet>   (run on server inside tmux)
T=${PORTSAR_SCRATCH:?set PORTSAR_SCRATCH to a scratch directory}
MM="$T/bin/micromamba run -r $T/mamba -n ps"
cd $T/code
PYTHONPATH=src nice -n 10 $MM python -u -m portsar.infer.run_cfar --chipdir $T/data/chips/$1 --zones $2 --out $3 --k 5 --workers 6
echo EXIT $?
