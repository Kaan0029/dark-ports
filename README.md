# Dark Ports — counting ships at berth in Sentinel-1 radar

Radar satellites (ESA Sentinel-1) image every major port every few days, through cloud and at night. Existing
SAR ship detectors were built for the open sea and miss almost every ship **at the quay**, where a ship's echo
merges with cranes and the quay wall. This project builds a detector for the berth itself, trained with labels
derived automatically from AIS ship-tracking data, and turns its detections into a per-pass vessel census:
berth occupancy and anchorage queues.

Final report (ICML format): [`report/main.pdf`](report/main.pdf) · Slides: [`presentation/slides.pdf`](presentation/slides.pdf) ·
Course: COMS W4995-010, Columbia University ·
Author: Kaan Erdem

![Detections on a 2024 test pass at the Long Beach container terminals](assets/readme_gallery.png)
*One held-out 2024 pass. Circles: AIS ships ≥ 50 m aligned to the radar acquisition time. Crosses: detections.*

## Results

Held-out year 2024 at Los Angeles / Long Beach (77 passes, 3,783 AIS vessels ≥ 50 m; thresholds chosen on 2023):

| Detector | F1 (all zones) | Berth recall | Within-berth correlation* |
|---|---|---|---|
| xView3 1st-place model, off the shelf | 0.429 | 0.035 | 0.084 |
| CFAR (classical) | 0.402 | 0.255 | 0.130 |
| Location prior (no image; control) | 0.514 | 0.908 | 0.000 |
| **Ours** (U-Net / ResNet-34, VV+VH) | **0.840** | **0.763** | **0.593** |

\*Correlation of detected and AIS counts across passes within 27 one-kilometre berth cells, after removing cell
and pass means: a model that only memorised where berths are scores 0.

Scaling the pipeline to **18 ports** (14 US, 4 Danish; 22,467 image chips 2016–2025, 809k AIS labels) shows that a
detector trained on one port transfers poorly to new ports, and that training on nine ports does not by itself
close the gap (report §5.3). All numbers come from the scripts in this repository; the experiment log is
[`RESULTS_INDEX.md`](RESULTS_INDEX.md).

## Quick start: end-to-end demo

Requirements: Python 3.11 and [uv](https://docs.astral.sh/uv/). No accounts or API keys are needed.

```bash
git clone https://github.com/Kaan0029/dark-ports.git && cd dark-ports
uv sync                                         # installs dependencies into .venv
uv run python -m portsar.demo --date 2024-06-15
```

The demo

1. searches Microsoft Planetary Computer for the Sentinel-1 pass over LA/LB nearest the date,
2. downloads it and resamples it onto the fixed 10 m port grid (VV + VH),
3. runs the trained detector (`models/dark_ports_lalb_unet_r34.pt`, 49 MB),
4. assigns each vessel to a zone (berth / near-shore / open water) and prints the census:

```
[1/4] searching Planetary Computer for a Sentinel-1 pass over Los Angeles / Long Beach near 2024-06-15 ...
      S1A_54284_432747  2024-06-12 01:58 UTC  ascending  (1 slice(s), 90% of the port covered)
...
Vessel census, Los Angeles / Long Beach, 2024-06-12 01:58 UTC
zone         vessels  >= 100 m   median length (m)
berth             52        34                 196
near-shore         6         5                 174
open water         8         8                 254
```

and writes `demo_out/<pass>_detections.csv` plus an overlay image (about 1 minute on a laptop; runs on CUDA,
Apple MPS or CPU). Try other dates, e.g. `--date 2021-10-15` (the peak of the 2021 port congestion).

![Demo output](assets/demo_example.png)

## How it works

```
Sentinel-1 RTC pass ──► U-Net / ResNet-34 ──► heatmap peaks ──► vessels per zone (berth / near-shore / open)
        ▲                     ▲  training
   all passes ──► zones       │
AIS tracks ──► align to radar time (interpolation, antenna offset, layover, Doppler shift) ──► targets
```

* **Labels without annotation.** AIS positions are interpolated to the radar acquisition instant, moved from the
  antenna to the hull centre, and corrected for the Doppler azimuth shift of moving ships
  (`portsar.label.ais_align`, `portsar.label.doppler`; verified: slope 0.95 between predicted and observed shift).
* **Zones that keep berths.** A land mask from radar composites puts busy berths on land. We mark water where a
  pixel is dark in at least 5 % of passes and add a 150 m quay band (`portsar.aoi.watermask`, `portsar.aoi.rezone`).
* **Detector.** U-Net with an ImageNet ResNet-34 encoder, CenterNet-style heatmap + log-length head,
  penalty-reduced focal loss, ignore discs for uncertain labels (`portsar.train.nearshore`,
  `portsar.train.multiport`).
* **Evaluation.** Hungarian matching to AIS (150 m gate), per-zone recall / precision / F1 with bootstrap
  intervals, a location-prior control and a within-berth correlation test (`portsar.label.compare_detectors`,
  `portsar.label.berth_variation`).

## Repository layout

| Path | Contents |
|---|---|
| `src/portsar/ingest/` | Sentinel-1 search and chipping (Planetary Computer), AIS from NOAA MarineCadastre and the Danish Maritime Authority, PortWatch, Global Fishing Watch |
| `src/portsar/aoi/` | port areas, water mask from the scene time series, zones |
| `src/portsar/label/` | AIS-to-radar alignment, Doppler correction, label building, matching, evaluation, verification-set tools |
| `src/portsar/train/` | single-port and multi-port detector training and tiled inference |
| `src/portsar/infer/` | CFAR baseline, off-the-shelf xView3 wrapper |
| `src/portsar/index/` | anchorage-queue index and its validation against AIS / Global Fishing Watch |
| `src/portsar/demo.py` | the end-to-end demo |
| `scripts/` | experiment drivers (`phase0_compare.sh`, `phase1_server.sh` steps: search, chips, AIS, zones, labels, train, inference) |
| `configs/` | port areas and the frozen Phase 1 port/time splits |
| `results/` | metrics, logs and figures behind every number in the report |
| `report/` | LaTeX source of the report, `figures.py` (regenerates all figures from `results/`) |
| `tests/` | unit tests (`uv run pytest -q`) |

## Reproducing the experiments

The full pipeline downloads about 0.8 TB of imagery and runs on a GPU server; steps are resumable and
parallel per port area. Set `PORTSAR_SCRATCH` to a scratch directory, create the environment there with
`remote/server_setup.sh`, copy the repository to `$PORTSAR_SCRATCH/code`, and run the Phase 1 steps:

```bash
bash scripts/phase1_server.sh search                 # Sentinel-1 passes per port area (2016-01 → 2025-06)
bash scripts/phase1_server.sh chips                  # download + resample to the port grids
bash scripts/phase1_server.sh ais_us                 # MarineCadastre AIS, days with a pass
bash scripts/phase1_server.sh ais_dk                 # Danish Maritime Authority AIS
bash scripts/phase1_server.sh zones  <parts...>      # water mask and zones
bash scripts/phase1_server.sh labels <parts...>      # AIS → radar-aligned labels
bash scripts/phase1_server.sh train_r1               # multi-port detector
bash scripts/phase1_server.sh teacher <parts...>     # tiled inference
```

The Phase 0 (single-port) comparison is `scripts/phase0_compare.sh`. Report figures: `uv run python
report/figures.py` (needs the Phase 0 data under `data/`); report PDF: `cd report && tectonic main.tex`.

## Data sources and licences

* Sentinel-1 RTC via Microsoft Planetary Computer (Copernicus open data; contains modified Copernicus Sentinel data).
* AIS: NOAA/BOEM MarineCadastre (US public domain); Danish Maritime Authority (open data).
* IMF PortWatch (port calls); Global Fishing Watch API (CC BY-NC 4.0; derived series in `results/` are for
  non-commercial use).
* xView3 first-place solution (Eugene Khvedchenya) used as an off-the-shelf baseline.

See [`LICENSES.md`](LICENSES.md) for details.
