#!/bin/bash
# usage: xv3_only.sh <port>...   off-the-shelf xView3 on pre-holdout pilot passes only (resumable)
T=${PORTSAR_SCRATCH:?set PORTSAR_SCRATCH to a scratch directory}
MM="$T/bin/micromamba run -r $T/mamba -n ps"
cd $T/code
for k in "$@"; do
  CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=src nice -n 10 $MM python -u -m portsar.infer.xview3_offshelf \
    --jit $T/ext/xview3_1st/weights/traced_ensemble.jit --chipdir $T/data/chips/$k \
    --outdir $T/data/det/xv3_offshelf/$k --only $(cat $T/data/labels/${k}_pilot_ids.txt) 2>&1 | grep --line-buffered -v -i warn
  echo "XV3_PORT_EXIT $k ${PIPESTATUS[0]}"
done
echo XV3_ALL_DONE
