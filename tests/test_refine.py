import pandas as pd

from portsar.label.refine import match_pass


def test_length_and_gate():
    lab = pd.DataFrame({"row": [100.0, 200.0, 300.0], "col": [100.0, 200.0, 300.0],
                        "length": [200.0, 200.0, 200.0], "moving": [False, False, True], "zone": 1})
    blobs = pd.DataFrame({"row": [105.0, 200.0, 300.0, 500.0], "col": [100.0, 230.0, 320.0, 500.0],
                          "length_m": [40.0, 190.0, 210.0, 100.0]})
    out, un = match_pass(lab, blobs)
    # label 0: only blob within 150 m is 40 m long (ratio 5 > 3) -> ais_only
    assert out.match.tolist() == ["ais_only", "ais_only", "matched"]
    # label 1: blob 300 m away (> 150 m gate, stationary); label 2 moving: 200 m <= 250 m gate
    assert out.loc[2, "match_d_m"] == 200.0
    assert len(un) == 3


def test_one_to_one_prefers_closer_and_length():
    lab = pd.DataFrame({"row": [0.0, 0.0], "col": [0.0, 6.0], "length": [100.0, 300.0], "zone": 1})
    blobs = pd.DataFrame({"row": [0.0, 0.0], "col": [3.0, 3.5], "length_m": [290.0, 110.0]})
    out, un = match_pass(lab, blobs)
    assert out.match.eq("matched").all() and un.empty
    assert out.loc[0, "blob_len_m"] == 110.0 and out.loc[1, "blob_len_m"] == 290.0


def test_combine_blobs_berth_from_teacher_only():
    import numpy as np

    from portsar.label.refine import combine_blobs

    Z = np.array([[1, 2, 3]], dtype=np.uint8)
    cfar = pd.DataFrame({"pass_id": "p", "row": [0, 0, 0], "col": [0, 1, 2], "length_m": 50.0, "zone": [1, 2, 3]})
    teach = pd.DataFrame({"pass_id": "p", "row": [0, 0, 0], "col": [0, 1, 0], "length_m": 80.0,
                          "score": [0.9, 0.9, 0.1]})
    b = combine_blobs(cfar, teach, Z)
    assert sorted(b.src) == ["cfar", "cfar", "teacher"]
    assert set(b[b.src == "teacher"].zone) == {1} and set(b[b.src == "cfar"].zone) == {2, 3}
