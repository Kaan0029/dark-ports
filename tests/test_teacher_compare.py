import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from portsar.stats.teacher_compare import compare_part, summarise


def test_compare_part(tmp_path):
    z = np.ones((100, 100), np.uint8)
    z[:, 50:] = 3
    zp = tmp_path / "z.tif"
    with rasterio.open(zp, "w", driver="GTiff", height=100, width=100, count=1, dtype="uint8",
                       crs="EPSG:32615", transform=from_origin(0, 1000, 10, 10)) as ds:
        ds.write(z, 1)
    lab = pd.DataFrame({"pass_id": "p", "row": [10.0, 20, 30, 40], "col": [10.0, 20, 70, 80],
                        "length": [150.0, 50, 200, 120], "moving": [False, False, False, True],
                        "category": ["cargo", "cargo", "tanker", "cargo"], "zone": [1, 1, 3, 3]})
    det = pd.DataFrame({"pass_id": "p", "row": [10.5, 30.0, 41.0, 90.0], "col": [10.0, 70.5, 80.0, 90.0],
                        "length_m": [140.0, 210, 110, 60], "score": [0.9, 0.5, 0.6, 0.3]})
    L, D = compare_part(lab, det, zp, 0.15)
    assert len(L) == 3  # moving vessel is not a target
    assert sorted(L.match) == ["ais_only", "matched", "matched"]
    assert int((~D.matched).sum()) == 1  # det near the moving vessel is matched, the far one is not
    s = pd.DataFrame(summarise(L, D, 1)).set_index(["zone", "len_bin"]).recall
    assert s[("berth", ">=100")] == 1.0 and s[("berth", "25-100")] == 0.0
    assert s[("open", "unmatched_det_per_pass")] == 1.0
    L2, _ = compare_part(lab, det, zp, 0.55)  # only two detections survive
    assert int((L2.match == "matched").sum()) == 1
