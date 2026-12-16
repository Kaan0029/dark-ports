"""Load AOI configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Port:
    key: str
    name: str
    portwatch_ids: tuple[str, ...]
    bbox: tuple[float, float, float, float]  # west, south, east, north
    utm_epsg: int


def load_ports(path: str | Path = REPO / "configs/aoi/pilot.yaml") -> dict[str, Port]:
    cfg = yaml.safe_load(Path(path).read_text())["ports"]
    return {
        k: Port(
            k,
            v["name"],
            tuple(v["portwatch_ids"]),
            tuple(v["bbox"]),
            int(v["utm_epsg"]),
        )
        for k, v in cfg.items()
    }
