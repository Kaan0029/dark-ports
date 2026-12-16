#!/bin/bash
# Remaining Phase 0 GPU work on the Mac (Apple MPS) while the shared server GPUs are full.
# Same code, data, hyper-parameters and seeds as the server runs; only the device differs.
# Resumable: a step is skipped if its output exists. Run inside tmux:
#   tmux new -d -s mac "caffeinate -i bash scripts/mac_runs.sh >> logs/mac_runs.log 2>&1"
set -u
cd "$(dirname "$0")/.."
I=data/interim; D=data/processed/det
PY="uv run python -u -m"
mkdir -p logs
log() { echo "$(date '+%F %T') $*"; }

train() {  # train <run> [args]
  run=$1; shift
  if grep -q TRAIN_DONE logs/mac_tr_$run.log 2>/dev/null; then log "skip train $run"; return; fi
  log "START train $run"
  $PY portsar.train.nearshore train --labels $I/server_labels/lalb_ais_labels.parquet \
    --chipdir $I/chips/lalb --zones $I/server_zones/lalb_zones_v3.tif --out $I/ckpt/$run "$@" \
    >> logs/mac_tr_$run.log 2>&1
  grep -q TRAIN_DONE logs/mac_tr_$run.log && log "OK train $run" || { log "FAIL train $run"; exit 1; }
}
infer() {  # infer <run> <chipdir> <passes> <splits> <outdir>
  run=$1; out=$5
  if [ -f $out/detections.parquet ]; then log "skip infer $run -> $out"; return; fi
  log "START infer $run -> $out"
  $PY portsar.train.nearshore infer --ckpt $I/ckpt/$run/best.pt --chipdir $2 \
    --passes-file $3 --splits $4 --outdir $out >> logs/mac_inf_$(basename $out).log 2>&1
  [ -f $out/detections.parquet ] && log "OK infer $out" || { log "FAIL infer $out"; exit 1; }
}

# every chip must be copied and counted first (data/interim/chips/.pull_done)
until [ -f $I/chips/.pull_done ]; do sleep 60; done
# 0. device check: re-run the server-trained nsA seed 0 on the Mac (compared offline with the server output)
infer nsA_vvvh_r34 $I/chips/lalb $I/server_labels/lalb_ais_labels_passes.parquet val,test $I/det_mps_check/nsA_vvvh_r34
# 1. seeds (nsB_s1 retrained from scratch: the server run died at epoch 21; partial kept as *_server_partial)
infer nsA_vvvh_r34_s2 $I/chips/lalb $I/server_labels/lalb_ais_labels_passes.parquet val,test $D/nearshore/nsA_vvvh_r34_s2
train nsB_vv_r34_s1 --no-vh --seed 1
infer nsB_vv_r34_s1 $I/chips/lalb $I/server_labels/lalb_ais_labels_passes.parquet val,test $D/nearshore/nsB_vv_r34_s1
train nsB_vv_r34_s2 --no-vh --seed 2
infer nsB_vv_r34_s2 $I/chips/lalb $I/server_labels/lalb_ais_labels_passes.parquet val,test $D/nearshore/nsB_vv_r34_s2
log SEEDS_DONE
# 2. out-of-domain ports, pre-holdout pilot passes only
for p in rotterdam ningbo; do
  infer nsA_vvvh_r34 $I/chips/$p $I/server_labels/${p}_pilot_passes.parquet pilot $D/nearshore_ood/nsA_vvvh_r34_$p
done
# 3. off-the-shelf xView3 on the remaining pre-holdout pilot passes (resumable per pass)
for p in rotterdam ningbo; do
  log "START xv3 $p"
  $PY portsar.infer.xview3_offshelf --jit $I/ext/traced_ensemble.jit --chipdir $I/chips/$p \
    --outdir $D/xv3_offshelf/$p --only $(cat $I/server_labels/${p}_pilot_ids.txt) \
    2>&1 | grep --line-buffered -v -i warn >> logs/mac_xv3_$p.log
  log "xv3 $p exit ${PIPESTATUS[0]}"
done
log MAC_RUNS_DONE
