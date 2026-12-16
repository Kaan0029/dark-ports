#!/bin/bash
# Reproduce results/phase0/compare_lalb/* from detections on the Mac. Includes every near-shore
# run whose detections exist (seeds 0/1/2 of variants A = VV+VH, B = VV only).
set -e
cd "$(dirname "$0")/.."
L=data/processed/labels/lalb_ais_labels.parquet
Z=data/processed/zones/lalb_zones_v3.tif
O=results/phase0/compare_lalb
D=data/processed/det
DET=(xv3_offshelf=$D/xv3_offshelf_lalb_all.parquet cfar=$D/cfar/lalb_v3.parquet:cfar_z location_prior=$D/prior_lalb.parquet)
for v in nsA_vvvh nsB_vv; do
  for s in "" _s1 _s2; do
    f=$D/nearshore/${v}_r34$s/detections.parquet
    [ -f $f ] && DET+=(${v}$s=$f)
  done
done
echo "detectors: ${DET[*]}"
uv run python -m portsar.label.compare_detectors --labels $L --zones $Z --n-boot 300 --out $O --det "${DET[@]}"
uv run python -m portsar.label.berth_variation --labels $L --zones $Z --thresholds $O/test_metrics.csv --out $O/berth_variation_test.json --det "${DET[@]}"
uv run python -m portsar.label.paired_diff --labels $L --zones $Z --thresholds $O/test_metrics.csv --out $O/paired_diff_test.csv \
  --det "${DET[@]}" --pairs nsA_vvvh:nsB_vv nsA_vvvh:cfar nsA_vvvh:xv3_offshelf nsA_vvvh:location_prior
