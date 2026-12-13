"""Stage 2 — detection: the live/dead overlap resolution, and (opt-in) the real detectors on test crops.

The overlap rule (liveanddeadmodels.resolve_overlaps, used by predict and predict_image):
  for each live box, in order: the FIRST dead box (in order, not already dropped) with IoU > 0.5 is sent with it
  to the crop classifier as the union crop; the classifier's class wins, the other box is dropped; then the
  live box is done (no second dead box is considered). Pinned with stub models so it runs without weights, and
  checked against a plain pairwise reference loop on random boxes.
"""

import os
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import box_df, needs_test_data, needs_weights, test_data_dir, weights_dir

from Treedetect import liveanddeadmodels as mort
from Treedetect.geometry import compute_iou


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


def _reference_resolve(live, dead, image, classify):
    """The original pairwise loop from MortalityPrediction.predict (kept here as the oracle)."""
    drop_l, drop_d = set(), set()
    for i, row in live.iterrows():
        for j, drow in dead.iterrows():
            if j in drop_d:
                continue
            if compute_iou(row.values[0:4], drow.values[0:4]) > 0.5:
                x0, y0 = int(min(row.xmin, drow.xmin)), int(min(row.ymin, drow.ymin))
                x1, y1 = int(max(row.xmax, drow.xmax)), int(max(row.ymax, drow.ymax))
                crop = image[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                if classify(crop) == "Dead":
                    drop_l.add(i)
                else:
                    drop_d.add(j)
                break
    return live.drop(list(drop_l)), dead.drop(list(drop_d))


@pytest.mark.parametrize("seed", range(5))
def test_resolve_overlaps_matches_reference_on_random_boxes(seed):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, size=(300, 300, 3), dtype=np.uint8)

    def boxes(n, label):
        xy = rng.uniform(0, 260, size=(n, 2))
        wh = rng.uniform(5, 40, size=(n, 2))
        df = pd.DataFrame(np.hstack([xy, xy + wh]), columns=["xmin", "ymin", "xmax", "ymax"])
        df["label"] = label
        df["score"] = rng.uniform(0.3, 1, n)
        return df.set_index(rng.permutation(n * 3)[:n])  # non-contiguous index, as after DeepForest's concat

    live, dead = boxes(60, "Alive"), boxes(60, "Dead")
    shifted = live.sample(20, random_state=seed).copy()  # 20 forced overlaps: live boxes shifted by 1 px, relabelled
    shifted[["xmin", "ymin", "xmax", "ymax"]] += 1
    shifted["label"] = "Dead"
    dead = pd.concat([dead, shifted])
    dead.index = range(len(dead))

    def classify(crop):
        return "Dead" if crop.mean() < 127.5 else "Alive"

    l_ref, d_ref = _reference_resolve(live, dead, image, classify)
    l_new, d_new, n = mort.resolve_overlaps(live, dead, image, classify)
    pd.testing.assert_frame_equal(l_new, l_ref)
    pd.testing.assert_frame_equal(d_new, d_ref)
    assert n == (len(live) - len(l_new)) + (len(dead) - len(d_new)) > 0


def test_detector_configs_pin_the_paper_thresholds():
    """Both detectors run at score_thresh 0.3, the setting of the 2026 one-detector analysis."""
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
def test_real_detection_smoke(tmp_path, monkeypatch):
    tile = Path(test_data_dir()) / "tiles" / "mn_2025.tif"
    monkeypatch.chdir(tmp_path)
    out = _real_predictor().predict(tile_path=str(tile))
    assert list(tmp_path.iterdir()) == []                # predicting writes nothing (no lightning_logs/) into the cwd
    assert set(out.label.unique()) <= {"Alive", "Dead"} and len(out) > 50
    assert out[["xmin", "ymin", "xmax", "ymax"]].notna().all().all()
    assert (out.score >= 0.3).all()


@pytest.mark.weights
@pytest.mark.slow
@needs_weights
@needs_test_data
def test_real_detection_matches_rerun_crop():
    """The one-detector rerun's raw boxes on the same crop (newmodelruns/test/e2e/predictions/raw)."""
    tile = Path(test_data_dir()) / "tiles" / "mn_2025.tif"
    want = pd.read_csv(Path(test_data_dir()) / "e2e" / "predictions" / "raw" / "mn_2025_raw.csv")
    got = _real_predictor().predict(tile_path=str(tile))

    def key(d):
        return set(d[["xmin", "ymin", "xmax", "ymax", "label"]].round(3).astype(str).agg("|".join, axis=1))

    assert key(got) == key(want)


def test_training_setup_with_and_without_validation():
    """Training without a validation CSV must not crash: no validation paths, no map_50 callbacks."""
    config = {"train": {}, "validation": {"csv_file": None, "root_dir": None}}
    mort._set_training_data(config, "/data/train/live.csv")
    assert config["train"] == {"csv_file": "/data/train/live.csv", "root_dir": "/data/train"}
    assert config["validation"] == {"csv_file": None, "root_dir": None}
    mort._set_training_data(config, "/data/train/live.csv", "/data/val/live_val.csv")
    assert config["validation"] == {"csv_file": "/data/val/live_val.csv", "root_dir": "/data/val"}

    assert mort._training_callbacks("/m", "run", 5, validate=False) == (None, [])
    checkpoint, callbacks = mort._training_callbacks("/m", "run", 5, validate=True)
    assert checkpoint is callbacks[0] and len(callbacks) == 2
    assert all(cb.monitor == "map_50" for cb in callbacks)


def test_default_weights_come_from_the_published_repo(monkeypatch):
    """MortalityPrediction() with no paths loads the published 2026 weights via Treedetect.weights."""
    import Treedetect.weights as weights
    fetched = []
    monkeypatch.setattr(weights, "download", lambda kind: fetched.append(kind) or f"/cache/{kind}")
    built = {}

    class _Model:
        def __init__(self, model=None, workers=0):
            built.setdefault("models", []).append(model)

    class _Crop:
        @staticmethod
        def load_from_checkpoint(checkpoint_path, **kw):
            built["crop"] = checkpoint_path
            return types.SimpleNamespace(to=lambda device: types.SimpleNamespace(eval=lambda: None))
    monkeypatch.setattr(mort, "LiveModel", _Model)
    monkeypatch.setattr(mort, "DeadModel", _Model)
    monkeypatch.setattr(mort, "CropModel", _Crop)
    mort.MortalityPrediction()
    assert fetched == ["live", "dead", "crop"]
    assert built == {"models": ["/cache/live", "/cache/dead"], "crop": "/cache/crop"}
    fetched.clear()
    mort.MortalityPrediction(livemodel="l.pth", deadmodel="d.pth", cropmodel="c.ckpt")
    assert fetched == []                                   # explicit paths never trigger a download


def test_weights_module():
    import Treedetect.weights as weights
    assert weights.DOI == "10.57967/hf/12385" and set(weights.FILES) == {"live", "dead", "crop"}
    with pytest.raises(ValueError):
        weights.download("sam")
