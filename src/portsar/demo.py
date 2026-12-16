"""End-to-end demo: one Sentinel-1 pass over the Port of Los Angeles / Long Beach -> vessel census.

    python -m portsar.demo --date 2024-06-15

1. searches Microsoft Planetary Computer (sentinel-1-rtc, no account needed) for the pass nearest the date,
2. downloads it onto the fixed 10 m port grid (VV + VH, dB),
3. runs the trained detector (U-Net / ResNet-34, CenterNet head; models/dark_ports_lalb_unet_r34.pt),
4. assigns each vessel to a zone (berth / near-shore / open water) and prints the census,
5. writes <out>/<pass_id>_detections.csv and an overlay figure <out>/<pass_id>.png.

The score threshold (0.255) was chosen on the 2023 validation passes; the model was trained on 2019-2022.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F

from portsar.ingest.s1_chip import NODATA, chip_pass, port_grid
from portsar.ingest.s1_search import passes, search_port
from portsar.train.nearshore import (
    PIX_M,
    build_model,
    make_input,
    pick_device,
    predict_maps,
)

ROOT = Path(__file__).resolve().parents[2]
PORT = {"name": "Los Angeles / Long Beach", "bbox": [-118.33, 33.62, -118.05, 33.80], "epsg": 32611,
        "zones": ROOT / "assets/lalb_zones_v3.tif"}
MODEL = ROOT / "models/dark_ports_lalb_unet_r34.pt"
ZONES = {1: "berth", 2: "near-shore", 3: "open water"}


def find_pass(date: str, window_days: int = 7, min_cover: float = 0.9) -> dict:
    t = pd.Timestamp(date, tz="UTC")
    lo, hi = t - pd.Timedelta(days=window_days), t + pd.Timedelta(days=window_days)
    items = search_port(PORT["bbox"], f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}")
    if items.empty:
        raise SystemExit(f"no Sentinel-1 pass within {window_days} days of {date}")
    p = passes(items)
    p = p[p.aoi_cover_frac >= min_cover]
    if p.empty:
        raise SystemExit("passes found, but none covers the port")
    p = p.assign(dt=(p.sensing_start - t).abs()).sort_values("dt")
    return p.iloc[0].to_dict()


def detect(chip: Path, orbit_state: str, dev) -> pd.DataFrame:
    ck = torch.load(MODEL, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    model = build_model(cfg["in_ch"], cfg["encoder"], pretrained=False)
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    model = model.to(dev).eval()
    with rasterio.open(chip) as ds:
        arr = ds.read([1, 2])
        tr = ds.transform
    x = make_input(arr[0], arr[1], 1.0 if orbit_state == "ascending" else -1.0)
    with torch.no_grad():
        y = predict_maps(model, x, dev, tile=1536, margin=256)
        hm = torch.sigmoid(y[0])
        peak = (hm == F.max_pool2d(hm[None, None], 9, 1, 4)[0, 0]) & (hm >= float(cfg["threshold"]))
        r, c = torch.nonzero(peak, as_tuple=True)
        score, length = hm[r, c], torch.expm1(y[1, r, c].clamp(min=0)) * PIX_M
    r, c, score, length = (v.cpu().numpy() for v in (r, c, score, length))
    return pd.DataFrame({"row": r, "col": c, "score": score.round(3), "length_m": length.round(0),
                         "x_utm": tr.c + (c + 0.5) * tr.a, "y_utm": tr.f + (r + 0.5) * tr.e})


def figure(chip: Path, det: pd.DataFrame, zones: np.ndarray, title: str, out: Path) -> None:
    import matplotlib.pyplot as plt

    with rasterio.open(chip) as ds:
        vv = ds.read(1).astype(float)
    vv[vv == NODATA] = np.nan
    fig, ax = plt.subplots(figsize=(11, 8.6))
    ax.imshow(vv / 100, cmap="gray", vmin=-25, vmax=5)
    cols = {"berth": "#f47230", "near-shore": "#33d6ff", "open water": "#00b894"}
    for z, col in cols.items():
        d = det[det.zone == z]
        ax.scatter(d.col, d.row, s=28, facecolors="none", edgecolors=col, linewidths=1.0,
                   label=f"{z}: {len(d)} vessels")
    ax.contour((zones == 1) & np.isfinite(vv), levels=[0.5], colors="#f2a600", linewidths=0.3, alpha=0.6)
    ax.set_title(title)
    ax.set_axis_off()
    ax.legend(loc="lower left", facecolor="black", labelcolor="white", framealpha=0.7)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="2024-06-15", help="YYYY-MM-DD; the nearest pass within a week is used")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[1/4] searching Planetary Computer for a Sentinel-1 pass over {PORT['name']} near {a.date} ...")
    p = find_pass(a.date)
    print(f"      {p['pass_id']}  {p['sensing_start']:%Y-%m-%d %H:%M} UTC  {p['orbit_state']}  "
          f"({p['n_slices']} slice(s), {p['aoi_cover_frac']:.0%} of the port covered)")

    print("[2/4] downloading and resampling onto the 10 m port grid (VV + VH) ...")
    transform, width, height = port_grid(PORT["bbox"], PORT["epsg"])
    r = chip_pass(p, PORT["epsg"], transform, width, height, str(out))
    chip = out / f"{p['pass_id']}.tif"
    valid = f", valid {r['valid_frac']:.0%}" if "valid_frac" in r else ", already downloaded"
    print(f"      {chip}  ({width} x {height} px{valid})")

    dev = pick_device(a.device)
    print(f"[3/4] detecting vessels (U-Net/ResNet-34 on {dev.type}) ...")
    det = detect(chip, p["orbit_state"], dev)

    print("[4/4] assigning vessels to zones ...")
    with rasterio.open(PORT["zones"]) as z:
        zones = z.read(1)
    zc = zones[det.row.to_numpy(int), det.col.to_numpy(int)]
    det["zone"] = pd.Series(zc).map(ZONES).fillna("land / no data").to_numpy()
    det.to_csv(out / f"{p['pass_id']}_detections.csv", index=False)

    print(f"\nVessel census, {PORT['name']}, {p['sensing_start']:%Y-%m-%d %H:%M} UTC")
    print(f"{'zone':<12}{'vessels':>8}{'>= 100 m':>10}{'median length (m)':>20}")
    for zn in ["berth", "near-shore", "open water"]:
        d = det[det.zone == zn]
        med = f"{d.length_m.median():.0f}" if len(d) else "-"
        print(f"{zn:<12}{len(d):>8}{int((d.length_m >= 100).sum()):>10}{med:>20}")
    water = det[det.zone.isin(ZONES.values())]
    title = f"{PORT['name']} — {p['pass_id']} — {p['sensing_start']:%Y-%m-%d %H:%M} UTC — {len(water)} vessels"
    figure(chip, water, zones, title, out / f"{p['pass_id']}.png")
    print(f"\nwrote {out / (p['pass_id'] + '_detections.csv')} and {out / (p['pass_id'] + '.png')} "
          f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
