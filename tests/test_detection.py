"""Stage 2 — detection: the live/dead overlap resolution, and (opt-in) the real detectors on test crops.

The overlap rule, as implemented in MortalityPrediction.predict:
  for each live box, in order: the FIRST dead box (in order, not already dropped) with IoU > 0.5 is sent with it
  to the crop classifier as the union crop; the classifier's class wins, the other box is dropped; then the
  live box is done (no second dead box is considered). Pinned here with stub models so it runs without torch
  weights; the vectorised version folded in from newmodelruns must keep these decisions identical.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import box_df, needs_test_data, needs_weights, test_data_dir, weights_dir

from Treedetect import liveanddeadmodels as mort


class _Stub:
    def __init__(self, df):
        self.df = df
        self.calls = []

    def init(self):
        return self

    def predict_tile(self, image, patch_size, thickness):
        self.calls.append({"shape": image.shape, "patch_size": patch_size})
        return self.df.copy()


def _predictor(monkeypatch, live, dead, image):
    mp = mort.MortalityPrediction.__new__(mort.MortalityPrediction)  # skip __init__ (no weights)
    mp.livemodel, mp.deadmodel = _Stub(live), _Stub(dead)
    crops = []

    def classify(crop):  # dark crop (left half of the image) -> Dead, bright -> Alive
        crops.append(crop.shape)
        return "Dead" if crop.mean() < 128 else "Alive"

    mp._classify_crop = classify
    monkeypatch.setattr(mort, "alphabandconvert", lambda path: image)
    monkeypatch.setattr(mort, "patch_size_from_raster", lambda path: 100)
    return mp, crops


@pytest.fixture
def image():
    img = np.zeros((200, 200, 3), np.uint8)
    img[:, 100:, :] = 255
    return img


def test_overlap_resolution_decisions(monkeypatch, image):
    live = box_df([(10, 10, 50, 50),      # A: overlaps D1 in the dark half -> classifier says Dead -> A dropped
                   (100, 100, 140, 140),  # B: overlaps D2 in the bright half -> Alive -> D2 dropped
                   (150, 10, 190, 50),    # C: no dead overlap -> kept
                   (10, 100, 50, 140)],   # E: overlaps D4 AND D5 (dark) -> E dropped on D4; D5 never considered
                  label="Alive", score=0.9)
    dead = box_df([(12, 12, 52, 52),      # D1
                   (102, 102, 142, 142),  # D2
                   (160, 120, 190, 150),  # D3: no live overlap -> kept
                   (12, 102, 52, 142),    # D4
                   (11, 101, 51, 141)],   # D5
                  label="Dead", score=0.8)
    mp, crops = _predictor(monkeypatch, live, dead, image)
    out = mp.predict(tile_path="unused.tif")
    kept = set(map(tuple, out[["xmin", "ymin", "xmax", "ymax", "label"]].itertuples(index=False)))
    assert kept == {(100, 100, 140, 140, "Alive"), (150, 10, 190, 50, "Alive"),
                    (12, 12, 52, 52, "Dead"), (160, 120, 190, 150, "Dead"),
                    (12, 102, 52, 142, "Dead"), (11, 101, 51, 141, "Dead")}
    assert crops == [(42, 42, 3), (42, 42, 3), (42, 42, 3)]  # three decisions, each on the union crop
    assert mp.livemodel.calls[0]["patch_size"] == 100 and mp.livemodel.calls[0]["shape"] == (200, 200, 3)


def test_no_suppression_when_one_model_is_empty(monkeypatch, image):
    live = box_df([(10, 10, 50, 50)], label="Alive", score=0.9)
    empty = live.iloc[0:0]
    mp, crops = _predictor(monkeypatch, live, empty, image)
    out = mp.predict(tile_path="unused.tif")
    assert len(out) == 1 and crops == []
    mp, _ = _predictor(monkeypatch, live, empty.assign(label="Dead"), image)
    assert len(mp.predict(tile_path="unused.tif", supress=False)) == 1


def test_supress_false_keeps_everything(monkeypatch, image):
    live = box_df([(10, 10, 50, 50)], label="Alive", score=0.9)
    dead = box_df([(12, 12, 52, 52)], label="Dead", score=0.8)
    mp, crops = _predictor(monkeypatch, live, dead, image)
    assert len(mp.predict(tile_path="unused.tif", supress=False)) == 2 and crops == []


def test_detector_configs_pin_the_paper_thresholds():
    """Both detectors run at score_thresh 0.3 (the one-detector rerun behind workflow/data)."""
    import yaml
    for name in ("livemodelconfig.yml", "deadmodelconfig.yml"):
        path = mort._cfg(name)
        assert os.path.exists(path), f"{path} missing: configs must ship with the package"
        with open(path) as f:
            assert yaml.safe_load(f)["retinanet"]["score_thresh"] == 0.3


# ---------------------------------------------------------------------------------------------
# Opt-in: the real detectors on the 120 m test crops (minutes; needs weights and the private tiles).
#   TREEDETECT_MODELS=~/Documents/dev/Treedetect/models TREEDETECT_TEST_DATA=.../newmodelruns/test \
#   uv run pytest -m weights tests/test_detection.py
# ---------------------------------------------------------------------------------------------
def _real_predictor():
    w = Path(str(weights_dir()))
    return mort.MortalityPrediction(livemodel=str(w / "2026_livemodel.pth"), deadmodel=str(w / "2026_deadmodel.pth"),
                                    cropmodel=str(w / "cropmodel.ckpt"))


@pytest.mark.weights
@pytest.mark.slow
@needs_weights
@needs_test_data
def test_real_detection_smoke():
    tile = Path(test_data_dir()) / "tiles" / "mn_2025.tif"
    out = _real_predictor().predict(tile_path=str(tile))
    assert set(out.label.unique()) <= {"Alive", "Dead"} and len(out) > 50
    assert out[["xmin", "ymin", "xmax", "ymax"]].notna().all().all()
    assert (out.score >= 0.3).all()


@pytest.mark.weights
@pytest.mark.slow
@needs_weights
@needs_test_data
@pytest.mark.xfail(strict=True, reason="RGB crop fix not folded in yet (fold-in plan commit 3): the package still "
                                        "swaps the classifier input to BGR, so overlap decisions differ")
def test_real_detection_matches_rerun_crop():
    """The one-detector rerun's raw boxes on the same crop (newmodelruns/test/e2e/predictions/raw)."""
    tile = Path(test_data_dir()) / "tiles" / "mn_2025.tif"
    want = pd.read_csv(Path(test_data_dir()) / "e2e" / "predictions" / "raw" / "mn_2025_raw.csv")
    got = _real_predictor().predict(tile_path=str(tile))

    def key(d):
        return set(d[["xmin", "ymin", "xmax", "ymax", "label"]].round(3).astype(str).agg("|".join, axis=1))

    assert key(got) == key(want)
