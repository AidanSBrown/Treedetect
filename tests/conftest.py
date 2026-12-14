"""Shared pytest fixtures: tiny synthetic rasters and tables so every stage of the pipeline can be
exercised in a second, with no private data and no model weights.

Conventions used throughout tests/:
  * CRS is EPSG:32618 (UTM 18N), the CRS of every Treedetect crown table.
  * `make_raster` writes a GeoTIFF whose top-left corner is (WEST, NORTH) at `res` metres per pixel,
    so a pixel (row, col) covers x in [WEST + col*res, WEST + (col+1)*res] and
    y in [NORTH - (row+1)*res, NORTH - row*res].
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))  # run against the checkout even without `uv sync`

CRS = "EPSG:32618"
WEST, NORTH = 470000.0, 4313040.0  # top-left corner of every synthetic raster


def make_raster(path, data, res=0.5, nodata=None, west=WEST, north=NORTH, dtype=None, crs=CRS):
    """Write `data` ((rows, cols) or (bands, rows, cols)) as a GeoTIFF at `path`; returns str(path)."""
    data = np.asarray(data)
    if data.ndim == 2:
        data = data[None]
    dtype = dtype or data.dtype
    with rasterio.open(
        str(path), "w", driver="GTiff", height=data.shape[1], width=data.shape[2], count=data.shape[0],
        dtype=dtype, crs=crs, transform=from_origin(west, north, res, res), nodata=nodata,
    ) as dst:
        dst.write(data.astype(dtype))
    return str(path)


@pytest.fixture
def rgb_tile(tmp_path):
    """100 x 80 px, 0.5 m, uint8 RGB. Bounds: x 470000-470050, y 4313000-4313040. Left half dark, right half bright."""
    arr = np.zeros((3, 80, 100), np.uint8)
    arr[:, :, 50:] = 200
    return make_raster(tmp_path / "tile.tif", arr)


@pytest.fixture
def dem(tmp_path):
    """20 x 25 px, 2 m float32 DEM whose value is the row index (0 at the top row). Nodata -9999 at (row 5, col 5)."""
    arr = np.tile(np.arange(20, dtype=np.float32)[:, None], (1, 25))
    arr[5, 5] = -9999
    return make_raster(tmp_path / "dem.tif", arr, res=2.0, nodata=-9999)


@pytest.fixture
def chm(tmp_path):
    """80 x 100 px, 0.5 m float32 height raster whose value is the column index / 4 (0 .. 24.75 m)."""
    arr = np.tile((np.arange(100, dtype=np.float32) / 4)[None, :], (80, 1))
    return make_raster(tmp_path / "chm.tif", arr, nodata=-9999)   # a declared nodata, as real CHMs have


def box_df(boxes, label="Alive", **extra):
    """Crown table from a list of (xmin, ymin, xmax, ymax); `label` may be a list."""
    df = pd.DataFrame(boxes, columns=["xmin", "ymin", "xmax", "ymax"])
    df["label"] = label
    for k, v in extra.items():
        df[k] = v
    return df


@pytest.fixture
def yearly_site(tmp_path):
    """Three synthetic flights of site 'aa' with known matches (see test_tracking.py for the story)."""
    years = {
        2019: box_df([(0, 0, 10, 10), (100, 100, 110, 110)], label=["Alive", "Alive"]),
        2020: box_df([(1, 1, 11, 11), (102, 102, 108, 108), (200, 200, 210, 210)], label=["Alive", "Dead", "Alive"]),
        2021: box_df([(0, 0, 10, 10), (201, 201, 211, 211)], label=["Alive", "Alive"]),
    }
    files = {}
    for y, df in years.items():
        p = tmp_path / f"aa_{y}_full.csv"
        df.assign(score=0.9, canopy_height=12.0, elevation=1.0).to_csv(p, index=False)
        files[y] = str(p)
    return files


def weights_dir():
    return os.environ.get("TREEDETECT_MODELS") or (REPO / "models" if (REPO / "models").exists() else None)


def test_data_dir():
    return os.environ.get("TREEDETECT_TEST_DATA")


needs_weights = pytest.mark.skipif(
    weights_dir() is None or not (Path(str(weights_dir())) / "2026_livemodel.pth").exists(),
    reason="no detector weights (set TREEDETECT_MODELS to a folder with 2026_livemodel.pth, 2026_deadmodel.pth, cropmodel.ckpt)",
)
needs_test_data = pytest.mark.skipif(
    test_data_dir() is None, reason="set TREEDETECT_TEST_DATA to the newmodelruns/test folder (tiles/ + e2e/)"
)
