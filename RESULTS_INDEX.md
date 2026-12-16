# RESULTS_INDEX

Every experiment (incl. failed/abandoned): date | id | config hash | git commit | seeds | metric summary | results path

| date | id | config | commit | seeds | summary | path |
|---|---|---|---|---|---|---|
| 2026-12-09 | P0-xv3off-lalb-v1z | xview3 1st-place traced ensemble, gamma0, tile 2048/1536, thr 0.3/0.5/0.7; zones v1 (p10) | 929a14b | n/a (inference) | 226 passes (partial AIS): thr0.3 recall≥50m all 0.65, AIS-prec 0.91 (length-filtered prec, later found invalid); berth recall 0.04; det lengths saturate ~110 m | results/phase0/eval_lalb/eval_xv3off_prelim_* |
| 2026-12-09 | P0-zones-lalb-v1/v2/v3 | v1 p10 Otsu; v2 dark-freq>=5%; v3 = v2 + 150 m land-side quay band | acd754e | n/a | AIS ships>=100 m on land mask per pass: v1 19.3, v2 17.2, v3 2.6 (60 passes) | data/processed/zones/, results/phase0/lalb_terminal_ais_overlay.png |
| 2026-12-09 | P0-xv3off-lalb-v3z | same detector; zones v3; AIS 2019-2024 (518/524 days) | acd754e | n/a | 729 passes, 152,949 AIS vessel-instances. thr0.2: recall(>=50 m) berth 0.026 / nearshore 0.884 / open 0.904; prec (all dets) 0.36/0.49/0.72. thr0.3: 0.006/0.805/0.767; prec 0.21/0.58/0.81 | results/phase0/eval_lalb/eval_xv3off_v3z_thr*.csv |
| 2026-12-09 | P0-geoloc-offset | matched static ships, thr0.3 v1 run | 929a14b | n/a | det-minus-AIS dx: ascending -76 m, descending +48 m (layover toward sensor) | (computed inline; to be scripted) |
| 2026-12-09 | P0-index-lalb | anchorage = xv3 dets (score>=0.3) in nearshore+open per pass, monthly mean | acd754e | n/a | corr with AIS(>=50 m) monthly 0.916 (72 mo), pass-level 0.824 (729); with PortWatch port calls 0.380 (95 mo, SUPERSEDED: included holdout months, see P0-index-lalb-v2). 2021 congestion peak visible | results/phase0/index_lalb* |
| 2026-12-09 | P0-geoloc-offset-v2 | portsar.label.geoloc_offset, xv3 thr0.3, static (SOG<0.5) AIS ≥50 m, all 737 labelled passes | 16a7006 | boot 300 | median dx ascending −78.5 m [−79.3, −77.7] (n=7974); descending +45.1 m [42.7, 47.2] (n=4101). Mean of the two ≈ −17 m: a constant part (xv3 x uses pixel corner, −5 m; rest unexplained) + layover ±~62 m | results/phase0/geoloc_offset_lalb_xv3.json |
| 2026-12-09 | P0-compare-lalb-baselines | compare_detectors: thr by val-2023 F1, test 2024 (77 passes), AIS ≥50 m recall | 16a7006 | boot 300 | F1 all: xv3 0.429, CFAR 0.402. Berth recall: xv3 0.035, CFAR 0.255. Open recall: xv3 0.914, CFAR 0.697 | results/phase0/compare_lalb/ |
| 2026-12-09 | P0-nsA-vvvh-r34 | U-Net R34 ImageNet, VV+VH+orbit+valid, CenterNet focal + L1 log-len, 512 crops 50% quay, 40×250×12, seed 0; train 2019–22 (579 passes) / val 2023 (81) / test 2024 (77) | b3fa119 | 0 | test F1 all 0.840 (xv3 0.429, CFAR 0.402); berth recall 0.763 [0.742,0.781], AIS-prec 0.864; nearshore F1 0.888; open F1 0.892 | results/phase0/compare_lalb/, ckpt server ckpt/nsA_vvvh_r34 |
| 2026-12-09 | P0-location-prior | image-free AIS density prior from train years (leakage control) | b3fa119 | n/a | test berth recall 0.908, prec 0.481, F1 0.629; all-zone F1 0.514 | results/phase0/compare_lalb/ |
| 2026-12-09 | P0-berth-variation | quay band in 1 km cells (27 cells ≥20 AIS), test 77 passes, thresholds from val | b3fa119 | n/a | corr(det, AIS≥50 m) per pass / two-way within-cell: nsA 0.641/0.593; CFAR 0.153/0.130; xv3 0.045/0.084; prior 0/0. Mean per pass: AIS 28.5, nsA 34.9, CFAR 18.9, xv3 3.2 | results/phase0/compare_lalb/berth_variation_test.json |
| 2026-12-09 | P0-nsB-vv-r34 | as nsA but VV only (--no-vh), seed 0 | 7f507fe | 0 | test F1 all 0.825; berth recall 0.756, prec 0.851; within-cell corr 0.532 | results/phase0/compare_lalb/ |
| 2026-12-09 | P0-paired-diff | paired pass bootstrap (2000) of test F1 differences, seed-0 models | 7f507fe | 0 | A−B all +0.014 [0.007,0.021], berth +0.010 [−0.001,0.020]; A−CFAR all +0.438; A−xv3 all +0.411, berth +0.747. Seed variance not included → seeds 1,2 queued (tmux seeds) | results/phase0/compare_lalb/paired_diff_test.csv |
| 2026-12-09 | P0-recall-by-length | compare_detectors LEN_BINS 50/100/150 m, thresholds from val, test 2024, seed-0 models | 1aea903 | 0 / boot 300 | berth recall ≥150 m (n=1846): xv3 0.039 [0.030,0.049]; CFAR 0.296; nsA 0.835 [0.818,0.852]; nsB 0.835; image-free prior 0.963 (→ recall alone is not evidence; see P0-berth-variation). All-zone ≥150 m: xv3 0.409, nsA 0.855. Rerun reproduced P0-compare/nsA/nsB numbers exactly | results/phase0/compare_lalb/test_recall_by_length.csv |
| 2026-12-09 | P0-zones-rot-ningbo-v3 | water mask v2 (dark-freq ≥5%, 1469/304 passes) + 150 m quay band + connected-water filter (components ≥2% of water after 300 m bridging) | 1aea903 | n/a | Rotterdam water kept 3,164,569/3,207,497 px, berth 1,195,722 px; Ningbo 11,802,334/11,890,329, berth 2,673,929. Residual: dark inland cluster NE of Nieuwe Waterweg stays in berth zone | results/phase0/zones_v3_rotterdam_ningbo.png, zones_v3_connectivity_check.png |
| 2026-12-09 | P0-teu-official | Port of LA monthly TEU | — | — | NOT OBTAINED: site returns HTTP 403 to automated fetch; needs manual download | — |
| 2026-12-09 | P0-index-lalb-v2 | as P0-index-lalb, passes and PortWatch cut at holdout start 2025-07-01 (815/1065 passes) | 8972c84+ | n/a | AIS corr unchanged (monthly 0.916/72 mo, pass 0.824/729); PortWatch corr 0.370 (77 mo) | results/phase0/index_lalb* |
| 2026-12-09 | P0-index-cfar-rot-ningbo | CFAR (cfar_z ≥34.946, threshold from LA/LB val, no retuning) nearshore+open per pass, monthly mean; pre-holdout (Rotterdam 1124, Ningbo 262 passes); zones v3 | 687e44e+ | n/a | corr with PortWatch port calls (77 mo): Rotterdam −0.347 (opposite trends), Ningbo 0.214. Exploratory (post hoc) first-difference corr: 0.176 / 0.144. Ningbo ~250–325 'vessels'/pass in anchorage zones → CFAR clutter; 2020 port-call collapse not visible. NULL: CFAR does not transfer as an index | results/phase0/index_cfar/ |
| 2026-12-09 | P0-nsA-vvvh-r34-s1 | as nsA, seed 1; scripts/phase0_compare.sh | a9856f6+ | 1 | test F1 all 0.832, berth 0.804 (recall 0.763, prec 0.850), nearshore 0.868, open 0.887. Seed-0→1 spread in F1 all 0.008 vs A−B gap 0.014 (seed 0) → variant gap not yet distinguishable from seed noise. nsB s1 / nsA s2 inference and nsB s2 training OOM-failed (other user filled both GPUs); requeued (tmux queue) | results/phase0/compare_lalb/ |
| 2026-12-09 | P0-gfw-validation | GFW 4Wings public-global-presence, speed <2 kn, our nearshore+open polygons, daily per vessel id, 2019-01→2025-06; main = CARGO mean present (Σh/24), monthly; corr in levels / first differences | 6e91831+ | n/a | LA/LB: GFW vs MarineCadastre AIS 0.919/0.593 (72 mo); xv3 index vs GFW 0.884/0.388 (78). Rotterdam CFAR −0.023/0.026 (GFW ≈1 slow cargo vessel in zones → AOI misses offshore anchorages). Ningbo CFAR 0.457/0.317; excl. Nov-2021 GFW dropout (post hoc) 0.491/0.470. Retracts 'Ningbo CFAR = clutter' (GFW all-type slow presence 200–500) | results/phase0/gfw_validation/ |

## P0-device-check — CUDA vs Apple MPS, same checkpoint (2026-12-10)
- What: server-trained nsA_vvvh_r34 (seed 0) re-inferred on the Mac (MPS) over the 158 LA/LB val+test passes, compared with its CUDA detections.
- Result: at the val threshold 0.255 both give 9492 detections; 9488/9492 (0.9996) CUDA detections have an MPS detection within 2 px; |score diff| median 0.0009, p99 0.0061, max 0.0108; |length diff| median 0.00 m, p99 5.91 m.
- Files: results/phase0/device_check/nsA_s0_cuda_vs_mps.txt; code scripts/device_check.py.
- Use: justifies mixing CUDA- and MPS-run seeds in the Phase 0 comparison (disclosed).

## P0-seeds — three training seeds per near-shore variant, LA/LB test 2024 (2026-12-10)
- Files: results/phase0/compare_lalb/seed_runs.csv, seed_summary.csv (scripts/seed_summary.py after scripts/phase0_compare.sh); train logs results/phase0/train_logs/*.jsonl.
- All-zone F1 mean (SD): VV+VH 0.8378 (0.0053), VV only 0.8229 (0.0075). Berth recall ≥150 m: 0.8440 (0.0174) vs 0.8362 (0.0095). Within-cell corr: 0.5721 (0.0205) vs 0.5456 (0.0177).
- Devices: nsA s0/s1/s2 and nsB s0 trained on CUDA (server); nsB s1/s2 trained on MPS (Mac); nsA s2 inference on MPS. See P0-device-check.

## P0-device-check (xv3 addendum, 2026-12-10)
- Off-the-shelf xView3 ensemble on 5 LA/LB passes, MPS vs the server's CUDA output: 435/435 detections ≥0.1, 149/149 ≥0.3 matched within 2 px; |score diff| max 0.0001. File: results/phase0/device_check/xv3_5pass_cuda_vs_mps.txt.

## P0-index-nsA-rot-ningbo — near-shore U-Net (nsA s0, trained on LA/LB only) as anchorage index (2026-12-10)
- Run: Mac/MPS inference on pre-holdout pilot passes (Rotterdam 1124, Ningbo 262 with chips; 9 Ningbo passes have no chip); val threshold 0.2553 from LA/LB, no retuning; nearshore+open per pass, monthly mean; zones v3. Files: results/phase0/index_nsA/, results/phase0/gfw_validation/{rotterdam,ningbo}_stats.json.
- vs PortWatch port calls (77 mo): Rotterdam 0.011, Ningbo 0.494.
- vs GFW slow CARGO mean present (pre-specified main measure; 78 mo; level / first diff): Rotterdam 0.064 / 0.156 (CFAR −0.023 / 0.026); Ningbo 0.588 / 0.145 (CFAR 0.457 / 0.317).
- Reading: Ningbo level agreement better than CFAR, month-to-month changes worse; Rotterdam still null (AOI misses the offshore anchorages, see P0-gfw-validation). xv3 comparison pending (Mac run).
- 2026-12-10 13:30 addendum — xv3 Rotterdam (thr 0.3, 1124 pre-holdout passes; results/phase0/index_xv3/): vs PortWatch 0.411 (77 mo); vs GFW slow CARGO mean −0.022 / −0.083 (78 mo). All three detectors null against GFW at Rotterdam (AOI issue).

## P0-anchorage-3det-ningbo — all three detectors vs GFW at Ningbo (2026-12-10 22:00)
- xv3 Ningbo (thr 0.3, 262 pre-holdout passes with chips, Mac/MPS): vs GFW slow CARGO mean 0.127 / 0.227 (78 mo); vs PortWatch −0.150.
- Post hoc excl. Nov 2021: CFAR 0.491/0.470, nsA 0.618/0.207, xv3 0.162/0.395 (ningbo_excl_2021-11_posthoc.csv).
- Block bootstrap (6-mo blocks, exploratory) of corr differences: nsA−CFAR levels +0.133 [−0.020, 0.285], changes −0.172 [−0.421, −0.029]; nsA−xv3 levels +0.464 [0.227, 0.672]; CFAR−xv3 levels +0.331 [0.174, 0.507]. File ningbo_corr_diff_blockboot.csv; scripts/corr_diff_boot.py.

## P1-doppler-check — moving-target azimuth shift verified against AIS, LA/LB (2026-12-11)
- What: 887 moving AIS vessels (SOG ≥2 kn, ≥50 m, nearshore+open) matched to xv3 detections (≤800 m), minus the per-orbit stationary offset (asc −78.3/+9.5 m, desc +44.9/−25.4 m E/N). Observed along-track offset regressed on predicted −(R/V)·v_los (src/portsar/label/doppler.py).
- Result: slope 0.953, intercept −6.3 m, R² 0.629; median |offset| 181.8 m → 103.9 m after correction.
- Files: results/phase1/doppler_check_lalb.{csv,png}; scripts/doppler_check.py; tests/test_doppler.py.
- Use: Phase 1 labels apply the shift to moving vessels (DECISIONS 2026-12-11).

## P1-gfw-sar-berth-gap — GFW SAR detections by zone, LA/LB 2024 (2026-12-11)
- GFW 4Wings `public-global-sar-presence:latest`, daily, HIGH resolution (0.01° cells), LA/LB pilot box, 2024; each cell assigned to the zone at its centre (approximate: cells are ~1 km).
- Detections in 2024: berth 1 (1 day), nearshore 92 (46 days), open 549 (59 days), land 1, nodata 10. For comparison, AIS (≥50 m) on our 77 test passes of 2024: berth 2295, nearshore 606, open 882 vessel-observations.
- Reading: GFW's Sentinel-1 product effectively excludes berths (consistent with its near-shore mask); it is a baseline only for open water / anchorages. Files: results/phase1/gfw_sar_lalb_2024_by_zone.csv, scripts/gfw_sar_lalb_2024.py.

## P1-refine-r0 — AIS ↔ blob matching on test ports with the round-0 teacher (2026-12-14)
- Labels v2 → refine (teacher nsA ≥ 0.15 at berths, CFAR k=5 elsewhere). Matched share, AIS ≥ 100 m: Houston 0.311, Port Everglades 0.276, Oakland 0.523; anchorage parts 0.84–0.93.
- Berth cargo/tanker ≥ 100 m stationary: Port Everglades n=710, CFAR 0.55, teacher≥0.15 0.16, ≥0.05 0.37, median max teacher score near ship 0.0; Houston n=12,949: 0.45 / 0.47 / 0.72 / 0.165.
- Reading: the LA/LB-only teacher transfers poorly across ports → round-1 multi-port teacher (DECISIONS 2026-12-14). Details memos/phase1_notes.md.

## P1-r1-train — round-1 multi-port teacher r1_vvvh_r34_s0 (2026-12-15)
- U-Net R34 VV+VH, Phase 0 recipe (40 epochs × 400 steps, bs 12), 14 parts of the 9 train ports, train period ≤ 2023, labels v2 targets (≥25 m, stationary, not a tow; ignore discs for moving vessels and tows); val = New Orleans + NY/NJ, val period 2024.
- 1,384 train passes, 44,735 positives (from the log's loaded event). Best val focal 2.979 (epoch 24; final train focal 0.82, val 2.87). Epochs 514–887 s (CPU-bound loader on a shared server).
- Files: results/phase1/train_logs/r1_vvvh_r34_s0.jsonl, _config.json; ckpt on server ckpt/r1_vvvh_r34_s0/best.pt.
- Val focal is not comparable to Phase 0 (different ports and labels). Detector quality → P1-teacher-r0-r1 (pending).

## P1-teacher-r0-r1 — round-0 (LA/LB only) vs round-1 (9 train ports) teacher on the test ports (2026-12-16)
- AIS-referenced proxy (src/portsar/stats/teacher_compare.py): recall of AIS targets (≥25 m, stationary, not a tow) by zone and length; unmatched detections per pass = upper bound on false alarms (includes non-AIS vessels). All pre-holdout passes; file results/phase1/teacher_compare_r0_r1.csv (also period = test only).
- Berth, AIS ≥100 m, thr 0.15 (recall; unmatched/pass): Houston r0 0.371; 14.1 → r1 0.343; 12.6. Port Everglades 0.133; 8.2 → 0.300; 13.7. Oakland 0.512; 31.3 → 0.460; 32.2.
- Across thresholds the two curves are close at equal unmatched rate: r1 clearly better only at Port Everglades, slightly worse at Oakland, about equal at Houston. r1 cuts unmatched detections in anchorages/open water by ~half (houston_anch1 9.1 → 4.1 per pass) at equal recall (≥100 m: 0.89 → 0.88). Berth recall vs AIS stays at 0.3–0.5 for large ships.
- Reading (null for the "more ports fixes transfer" hypothesis, on this proxy): the AIS proxy at berths is weak (AIS position error, stale positions, rafted ships), so a hand-verified set decides (built, not yet labelled). Round-1 is used for the verification candidates as planned (DECISIONS 2026-12-14).
