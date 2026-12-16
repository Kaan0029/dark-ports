# DECISIONS (dated log; alternatives + why rejected)

## 2026-12-09 — Primary Sentinel-1 source: Planetary Computer `sentinel-1-rtc`
- Chosen: PC `sentinel-1-rtc` (gamma0 RTC, UTM 10 m COGs, anonymous SAS signing, no account). Windowed reads warped onto a fixed per-port 10 m UTM grid; stored as int16 dB×100.
- Coverage check vs CDSE OData catalogue (Ningbo AOI): 2023 → PC 28 passes vs CDSE 31 S1A days (3 missing, ~10%); 2025-06..2026-12 → identical (32 S1A + 11 S1D). Missing passes can be back-filled from CDSE GRD later (needs account).
- Rejected: PC `sentinel-1-grd` (radar geometry + DN; would need our own calibration+geocoding); CDSE (account + slower bulk); GEE (account, export quotas).
- Caveat: xView3 models were trained on SNAP-processed **sigma0** dB; RTC is **gamma0** (terrain-flattened). Over flat sea gamma0 ≈ sigma0 / cos(θ_inc) → a +1 to +2.5 dB offset across IW incidence angles (30–46°). Effect on off-the-shelf model to be checked (sensitivity: subtract 10·log10(1/cos θ) with θ from the scene geometry).
- Observation: no S1A passes after 2026-06-28 at any pilot port in either PC or (for Ningbo) CDSE; S1C never covers Ningbo; S1D covers Ningbo from 2026-07-29. Era boundaries in figures are data-driven.

## 2026-12-09 — Port AOIs and zones (pilot)
- PortWatch exposes only port points (no port polygons; `PortWatch_boundaries` = countries). AOI = hand-set lon/lat box per port (configs/aoi/pilot.yaml) covering terminals + outer anchorages.
- Zones from a multi-temporal SAR land/water mask (Otsu on per-pixel 10th-percentile VV dB over ≤150 passes): berth = water ≤150 m from land; nearshore = 150 m–1 km; open ≥1 km. To be refined with AIS moored/anchored clusters (LA/LB) and OSM quays (Rotterdam has rich OSM berth tags; LA/LB OSM piers are dominated by marina piers; Ningbo Overpass query failed twice — retry).
- Rejected: OSM-only berth zones (marina piers, incomplete tagging in China); PortWatch polygons (not available).

## 2026-12-09 — AIS download location
- MarineCadastre daily files (250–340 MB/day) are downloaded and filtered **on the server** (public data, no credentials), keeping only rows inside the AOI box (+0.05°) within ±30 min of a pass; raw files deleted immediately. Only the filtered parquet comes back to the Mac. Rationale: ~150 GB passthrough is too slow over home internet.

## 2026-12-09 — Water mask v2 (dark frequency) replaces p10 Otsu
- Finding: v1 (p10 VV) labelled often-occupied berths as land. At LA/LB, about 19 AIS ships ≥100 m per pass sat on v1 land (median 150 m inside). This would erase the berth-occupancy signal.
- Chosen: Otsu threshold from p10 (as before), then water = pixel below that threshold in ≥5% of **all** passes (streamed count). A berth that is empty at least 1 pass in 20 becomes water. The per-pixel dark frequency is saved as band 4 of the composite.
- Rejected: OSM land/water polygons only (LA/LB OSM is mostly marina piers; China tagging is incomplete); lower percentile p1/min (noisier: one dark artefact flips land to water); AIS-only (not available at Ningbo).
- Residual risk: berths occupied in >95% of passes stay land. These are checked against the AIS-on-land count.

## 2026-12-09 — Precision in the AIS eval is not filtered by detected length
- Off-the-shelf xView3 lengths saturate near 110 m (training set dominated by small vessels), so filtering detections by predicted length ≥L makes precision meaningless. Recall is binned by AIS length; precision uses all detections in the zone (`det_len_filter=False`).

## 2026-12-09 — Zones v3: quay band
- Finding: even with v2, ~17 AIS ships ≥100 m per pass at LA/LB sat on "land" (moored ships at near-permanently occupied berths + SAR layover of hulls onto the quay).
- Chosen: berth zone = water ≤150 m from land **plus land ≤150 m from water** (`BERTH_LAND_M=150`, `portsar.aoi.rezone`). AIS on land drops to 2.6 ships ≥100 m per pass.
- Rejected: dilating water globally (would move true land into nearshore stats); OSM quay lines (incomplete outside Rotterdam).

## 2026-12-09 — Near-shore detector design (Phase 0)
- U-Net (smp, ResNet-34 ImageNet) trained on AIS-derived Gaussian peaks (σ=3 px, ships ≥25 m; ignore discs for short/unknown-length), CenterNet focal + 0.5·L1 log-length. Inputs VV, [VH], orbit sign (±1), valid mask.
- Orbit channel + vertical-flip-only augmentation because geolocation residuals differ by orbit direction (dx −78.5 m asc / +45.1 m desc at LA/LB); horizontal flips would swap the sign.
- Time split train 2019–2022 / val 2023 / test 2024; holdout ≥2025-07-01 never read.
- Leakage controls: image-free location prior (AIS density over the training years) and berth-variation test (two-way demeaned within-cell correlation). A detector that only memorises where berths are scores ~0 on the latter.
- Variants: A = VV+VH, B = VV-only; seeds 0/1/2 each; paired pass bootstrap for differences.

## 2026-12-09 — Fast nan-percentile
- `np.nanpercentile` on int16 stacks with nodata fell back to a per-pixel path (>3.5 h for Rotterdam/Ningbo). Replaced by a chunked sort (`fast_nanpercentile_int16`, numpy 'linear' method, unit-tested against numpy).

## 2026-12-09 — Holdout exposure in the LA/LB anchorage index (disclosure + fix)
- Found: `pilot_index` v1 used all chips, so the LA/LB index figure and its PortWatch correlation (0.380, 95 months) included 2025-07-01 → 2026-12 (frozen holdout). AIS-based numbers were unaffected (AIS only 2019–2024). No parameter was chosen using those months (threshold 0.3 and zones v3 fixed earlier), but the series was looked at.
- Fix: `pilot_index` now drops passes and PortWatch days ≥ `HOLDOUT_START` (2025-07-01, shared with build_labels). Recomputed: PortWatch corr 0.370 (77 months).
- Rule going forward: inference may run on holdout-period chips (they are on disk), but no detections from ≥2025-07-01 are read by any analysis, figure or table until the holdout is unfrozen. The xv3/CFAR detection files for those passes exist on disk and are excluded at read time.
- Second, subtler exposure: the water masks (p10 sample of 150 passes, dark frequency over all chips) for all three ports used chips from the holdout period too. This is unsupervised (no AIS, no outcome), but the zone geometry was shaped by holdout imagery. Kept for Phase 0, because rebuilding LA/LB zones would invalidate all LA/LB evaluations two days before the course deadline. **Phase 1 rule:** zones are rebuilt from passes < 2025-07-01 only (`watermask` gets an `--end` filter) and all Phase 0 numbers are recomputed on them.

## 2026-12-09 — GFW validation series for the anchorage index
- Chosen: GFW 4Wings `public-global-presence` (AIS), speed filter `<2` kn (lowest bin; GFW has no stationary flag), custom polygon = our nearshore+open zones (vectorised at 100 m, simplified 200 m), DAILY, group-by VESSEL_ID. Two daily measures: distinct slow vessels; mean number present = Σhours/24 (closer to a SAR snapshot). 2019-01 → 2025-06 only (holdout).
- Also for LA/LB, to check GFW against our MarineCadastre AIS before trusting it at Rotterdam/Ningbo.
- Rejected for now: GFW SAR detections (`public-global-sar-presence`) as the primary check — GFW excludes ~1 km from shore, so it only covers our open zone; port-visit events — port ids/anchorage lookup undocumented in API.
- Caveats: <2 kn includes slow-moving and drifting vessels; AIS reception (satellite saturation near busy Chinese coasts) may undercount at Ningbo. Licence CC BY-NC 4.0, attribution required.

## 2026-12-09 — Rotterdam AOI misses the anchorages (from GFW check)
- GFW low-speed AIS shows ~1 slow cargo vessel inside our Rotterdam nearshore+open zones (vs ~90 at Ningbo, ~39 at LA/LB in Oct 2021). Our hand-set box covers the port and river but not the offshore anchorage areas.
- Phase 0: report as is (null, explained). Phase 1: extend the Rotterdam AOI to the charted anchorage areas (OSM/S-57 anchorages), and check every AOI with GFW low-speed density before chipping.
- Correction: the earlier note that Ningbo CFAR counts are "clutter-dominated" was not supported; withdrawn in memo and notebook.

## 2026-12-11 — Phase 1 ports, splits and AIS sources (frozen before any Phase 1 result)
- Ports by rule (scripts/phase1_select_ports.py, configs/phase1/ports.csv): top 12 US ports by PortWatch cargo-vessel calls + Oakland + Tacoma (Pacific coverage); top 4 Danish ports. Alternative (hand-picked famous ports) rejected: selection by rule avoids choosing ports where the detector looks good.
- Port split by seeded random draw (20261211): val New Orleans, NY/NJ; test Houston, Port Everglades, Oakland; Danish ports = geographic-shift test. LA/LB fixed to train (used in Phase 0).
- Time split (pre-specified): train ≤2023, val 2024, test 2025H1; holdout ≥2025-07-01 untouched. (Phase 0 used ≤2022/2023/2024; Phase 0 numbers stay as reported.)
- US AIS source: NOAA OCM `https://noaaocm.blob.core.windows.net/ais/csv2/csv{Y}/ais-{Y}-{MM}-{DD}.csv.zst` (2016–2025, one schema). DMA: `aisdata.ais.dk` (daily 2024+, monthly ≤2023).

## 2026-12-11 — Labels v2: Doppler correction for moving vessels
Predicted azimuth shift −(R/V)·v_los verified at LA/LB (P1-doppler-check: slope 0.95, R² 0.63). Phase 1 labels shift moving vessels' positions by the predicted amount; vessels with SOG > 1 kn keep an "uncertain" flag because the residual is still ~100 m (AIS timing). Alternative (drop all movers) rejected: it removes channel/anchorage approach traffic that the index needs to exclude correctly.

## 2026-12-11 — Phase 1 AOIs: core box + recurring outer anchorages (before any Phase 1 imagery)
- v1 (stationary cargo/tanker AIS ≤ 40 km of the PortWatch point, 0.5–99.5 % extent + 2 km) missed Houston's
  Galveston anchorages: GFW slow cargo/tanker hours covered 99.8 % within 40 km but 74 % within 80 km.
- A single box including all at-anchor reports ≤ 80 km blew up Danish/Florida boxes (Aarhus 131 km tall) on
  one-off anchorings → rejected.
- Adopted (portsar.aoi.ais_aoi): core box as v1 + separate small boxes for *recurring* outer anchorages
  (2 km cells with ≥ 5 distinct at-anchor vessels on the 12 sample days, 40–80 km, nearest selected port;
  connected cells = one part; merged into the core if within 5 km). 29 AOI parts over 18 ports.
- 2 km gap enforced between boxes of different splits (South Louisiana train / New Orleans val touched).
- Check (results/phase1/aoi_gfw_coverage.csv, GFW 4Wings, independent of the AIS used to draw boxes):
  coverage of slow cargo/tanker hours ≥ 0.954 within 40 km for all 18 ports; Houston 0.929 within 80 km.
  Low 80 km values (Fredericia 0.44, Aarhus 0.66, Tacoma 0.67) lie at other, non-selected ports.
- Caveat to report: the Aarhus/Fredericia outer parts lie in the Great Belt and may serve transit traffic;
  the census keeps per-part series so they can be excluded.

## 2026-12-11 — Phase 1 imagery download staged; DMA archive gaps
- Planetary Computer RTC reads from the server run at ~2 MB/s per stream (West Europe storage) and ~20–28 s
  CPU per chip (deflate float32 decode); full set = 25,238 passes ≈ 830 GB ≈ 10 days at 3 parts × 6 workers.
- Order, not scope, changed: **stage A** = all passes 2024-01-01 … 2025-06-30 (val + test periods) + a fixed
  25 % sample of earlier passes (crc32(pass_id) % 4 == 0) = 8,857 passes; **stage B** = the rest, fetched
  afterwards with the same resumable job (SCHED=$P/s1_schedule) for the 2016– census.
- s1_chip reads aligned grids (same CRS, 10 m lattice) with a windowed read instead of a warp: bit-identical
  output (Houston pass S1A_10467_63637, 0 differing pixels), less CPU. Non-aligned items still warp.
- DMA AIS archive (S3 listing 2026-12-11): 2016-04 missing; 2017-02..06 named all_sources_*; no header,
  ';' and decimal comma in 2016; A/B/C/D (antenna offsets) only from 2018; **daily files end 2025-02-26**.
  → Danish test-period AIS covers 2025-01-01 … 02-26 only. Danish ports are the geographic-shift test
  across all years, so this limits only the "Danish × test period" cell; report it.

## 2026-12-12 — Land/water threshold guard for all-water AOI parts
- **Problem:** Otsu on the p10 composite assumes land and water are both present. houston_anch1 and anch2 (offshore Galveston anchorages, ~all water, p10 median -20.4 / -21.3 dB) got Otsu = -31.5 / -32.8 dB: calm sea was split from normal sea, and 94% of the box became "land", with 0 open-water pixels.
- **Fix:** `watermask.land_water_threshold`: use Otsu only when it falls in [-19, -13] dB; otherwise use -15.5 dB, the median of thresholds on mixed scenes (LA/LB -16.8, Ningbo -15.4, Rotterdam -15.8, Houston -14.7, Port Everglades -15.5, houston_anch3 -17.6). Tags `otsu_raw_db` and `threshold_fallback` are written into every zones raster. Mixed scenes are unchanged (the fallback does not trigger on any of them), so only houston_anch1/anch2 were rebuilt.

## 2026-12-14 — Round-1 (multi-port) teacher before the verification set
- **Evidence:** memos/phase1_notes.md (2026-12-14). The LA/LB-only teacher scores stationary berthed cargo/tanker ships >= 100 m far below its Phase 0 threshold at new ports (median max score near the ship 0.0 at Port Everglades, 0.165 at Houston).
- **Decision:** train a round-1 teacher on the 9 train ports (train period ≤ 2023, labels v2, AIS-only positives) and use it for refine and for the source-blind verification candidates. The verification set is built afterwards, so a weak candidate source does not cost labelling effort or bias which non-AIS vessels get seen. The round-0 → round-1 gain on the test ports is itself a reported result (cross-port generalisation).
- Test ports and the val/test periods stay unseen by every teacher.
