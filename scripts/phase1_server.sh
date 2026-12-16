#!/bin/bash
# Phase 1 data pipeline on the server (CPU / network only; no GPU, no credentials).
# Resumable: every step skips finished work; re-run the same command after any interruption.
#   bash scripts/phase1_server.sh search|chips|ais_us|ais_dk|zones <part...>|labels <part...>|teacher <part...>|cfar <part...>|refine <part...>|train_r1
# Inputs: configs/aoi/phase1.yaml (synced from the Mac). Outputs under $T/data/phase1/.
set -euo pipefail
T=${PORTSAR_SCRATCH:?set PORTSAR_SCRATCH to a scratch directory}
MM="$T/bin/micromamba run -r $T/mamba -n ps"
P=$T/data/phase1
cd $T/code
export PYTHONPATH=src
run() { nice -n 10 $MM python -u "$@"; }

case "$1" in
search)
  run -m portsar.ingest.s1_search --config configs/aoi/phase1.yaml --start 2016-01-01 --end 2025-06-30 \
      --out $P/s1_schedule
  run scripts/phase1_tables.py --config configs/aoi/phase1.yaml --sched $P/s1_schedule --out $P/tables
  echo SEARCH_DONE ;;
chips)
  # SCHED=$P/tables/stageA (default) or $P/s1_schedule (all passes = stage A + B; existing chips skipped)
  SCHED=${SCHED:-$P/tables/stageA}
  # NPAR parts at a time x 6 workers; per-stream speed from PC (West Europe) is ~2 MB/s, so streams add up
  tail -n +2 $P/tables/boxes.csv | cut -d, -f1-6 | \
    xargs -P ${NPAR:-3} -I{} bash -c 'IFS=, read k w s e n epsg <<< "{}";
      nice -n 10 '"$MM"' python -u -m portsar.ingest.s1_chip --passes '"$SCHED"'/${k}_passes.parquet \
        --bbox $w $s $e $n --epsg $epsg --outdir '"$P"'/chips/$k --start 2016-01-01 --workers 6 \
        > '"$T"'/logs/p1_chip_$k.log 2>&1 && echo "CHIP_DONE $k" || echo "CHIP_FAIL $k"'
  echo CHIPS_ALL_DONE ;;
ais_us)
  mkdir -p $P/ais_tmp_us
  # STAGE=_stageA (default) or STAGE= (all passes; finished days are skipped)
  run -m portsar.ingest.ais_multi --passes $P/tables/passes_US${STAGE-_stageA}.parquet --boxes $P/tables/boxes.csv \
      --outdir $P/ais --tmpdir $P/ais_tmp_us --workers 6
  echo AIS_US_DONE ;;
ais_dk)
  run -m portsar.ingest.ais_dma --passes $P/tables/passes_DK${STAGE-_stageA}.parquet --boxes $P/tables/boxes.csv \
      --outdir $P/ais --workers 6
  echo AIS_DK_DONE ;;
zones)
  # per part, after its chips are done: v2 water mask (pre-holdout chips only) -> v3 quay-band zones
  for k in "${@:2}"; do
    Z=$P/zones/$k
    [ -f $Z/${k}_zones_v3.tif ] && { echo "zones exist $k"; continue; }
    mkdir -p $Z
    run -m portsar.aoi.watermask --chipdir $P/chips/$k --out $Z/${k}_zones_v2.tif --end 2025-07-01
    run -m portsar.aoi.rezone --composite $Z/${k}_zones_v2_composite.tif --zones-in $Z/${k}_zones_v2.tif \
        --out $Z/${k}_zones_v3.tif
    echo "ZONES_DONE $k"
  done ;;
train_r1)
  # round-1 teacher (DECISIONS 2026-12-14): Phase 0 recipe on the 9 train ports' parts, val ports for selection
  TRAIN_PARTS=lalb,south_louisiana,south_louisiana_anch1,south_louisiana_anch2,savannah,savannah_anch1,savannah_anch2,baltimore,charleston,corpus_christi,jacksonville,virginia,virginia_anch1,tacoma
  VAL_PARTS=new_orleans,nynj
  RUN=${RUN:-r1_vvvh_r34_s${SEED:-0}}
  GPU=${GPU:-$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)}
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$GPU run -m portsar.train.multiport --root $P --train-parts $TRAIN_PARTS \
      --val-parts $VAL_PARTS --out $T/ckpt/$RUN --seed ${SEED:-0} --workers 8
  echo "TRAIN_R1_DONE $RUN" ;;
refine)
  # per part, after labels + cfar + teacher: AIS-blob matching (teacher at berths, CFAR elsewhere)
  RUN=${RUN:-nsA_vvvh_r34}
  SUF=$([ "$RUN" = nsA_vvvh_r34 ] && echo "" || echo "_$RUN")  # round 0 keeps the original name
  for k in "${@:2}"; do
    O=$P/labels/${k}_labels_v2r${SUF}.parquet
    [ -f $O ] && { echo "refine exists $k"; continue; }
    run -m portsar.label.refine --labels $P/labels/${k}_labels_v2.parquet --blobs $P/det/cfar_k5/${k}.parquet \
        --teacher $P/det/teacher0_$RUN/$k/detections.parquet --zones $P/zones/$k/${k}_zones_v3.tif --out $O
    echo "REFINE_STEP_DONE $k"
  done ;;
cfar)
  # CFAR (Phase 0 settings, k=5): baseline detector and blob source outside berths for label refine
  for k in "${@:2}"; do
    O=$P/det/cfar_k5/${k}.parquet
    [ -f $O ] && { echo "cfar exists $k"; continue; }
    mkdir -p $P/det/cfar_k5
    run -m portsar.infer.run_cfar --chipdir $P/chips/$k --zones $P/zones/$k/${k}_zones_v3.tif --out $O --k 5 --workers 4
    echo "CFAR_DONE $k"
  done ;;
teacher)
  # round-0 teacher = Phase 0 nsA_vvvh_r34 (trained on LA/LB 2019-22 only; LA/LB is a Phase 1 train port,
  # so no test/val port or period was seen). One GPU (the one with most free memory), all chips of the part.
  RUN=${RUN:-nsA_vvvh_r34}
  GPU=${GPU:-$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)}
  for k in "${@:2}"; do
    O=$P/det/teacher0_$RUN/$k
    [ -f $O/detections.parquet ] && { echo "teacher exists $k"; continue; }
    OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$GPU run -m portsar.train.nearshore infer --ckpt $T/ckpt/$RUN/best.pt \
        --chipdir $P/chips/$k --passes-file $P/tables/stageA/${k}_passes.parquet --splits "" --tile 1536 --margin 256 --outdir $O
    echo "TEACHER_DONE $k"
  done ;;
labels)
  # per part, after chips + zones + AIS: labels v2 (antenna offset, Doppler shift, splits)
  for k in "${@:2}"; do
    read -r epsg lat split <<< "$(awk -F, -v k=$k 'NR>1 && $1==k {print $6, ($3+$5)/2, $10}' $P/tables/boxes.csv)"
    mkdir -p $P/labels
    ls $P/chips/$k | sed -n 's/\.tif$//p' | grep -v '\.tmp$' > $P/labels/${k}_chips.txt
    run -m portsar.label.build_labels_v2 --port $k --port-split $split --passes $P/s1_schedule/${k}_passes.parquet \
        --ais-dir $P/ais/$k --zones $P/zones/$k/${k}_zones_v3.tif --epsg $epsg --lat $lat \
        --chips $P/labels/${k}_chips.txt --out $P/labels/${k}_labels_v2.parquet
  done ;;
esac
