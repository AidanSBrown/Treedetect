"""Stage 3 end to end — georeference_site_year: pixel boxes -> attributed, filtered crowns for one flight."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from conftest import CRS, NORTH, WEST, box_df, make_raster
from shapely.geometry import box

from Treedetect.pipeline import georeference_site_year, run_site_years


@pytest.fixture
def inputs(tmp_path, rgb_tile, dem, chm):
    """Two pixel boxes on the 100x80 px, 0.5 m tile: A at px (40,10)-(44,14) -> centre (WEST+21, NORTH-6);
    B at px (2,2)-(6,6) -> centre (WEST+2, NORTH-2), which lies inside the marsh square below."""
    raw = tmp_path / "raw.csv"
    box_df([(40, 10, 44, 14), (2, 2, 6, 6)], label=["alive", "DEAD"], score=[0.9, 0.8], tile="t").to_csv(raw, index=False)
    dtm = make_raster(tmp_path / "dtm.tif", np.full((80, 100), 25.0, np.float32))
    marsh = tmp_path / "marsh.shp"
    gpd.GeoDataFrame(geometry=[box(WEST, NORTH - 5, WEST + 5, NORTH)], crs=CRS).to_file(marsh)
    return {"raw": str(raw), "tile": rgb_tile, "dem": dem, "chm": chm, "dtm": dtm,
                "rules": [{"kind": "marsh", "reason": "marsh", "layer": (str(marsh), "polygon", None)}]}


def test_georeference_site_year(inputs, tmp_path):
    out = tmp_path / "aa_2025_full.csv"
    kept, counts = georeference_site_year(inputs["raw"], inputs["tile"], "aa", 2025, dem=inputs["dem"], chm=inputs["chm"],
                                          dtm=inputs["dtm"], datums={"aa": (0.0, 2.0)}, rules=inputs["rules"],
                                          out_csv=str(out), all_csv=str(tmp_path / "all.csv"))
    assert counts == {"kept": 1, "marsh": 1}
    assert len(kept) == 1 and kept.label.iloc[0] == "Alive"          # title-cased; the marsh crown dropped
    row = kept.iloc[0]
    assert row.xmin == pytest.approx(WEST + 20) and row.ymin == pytest.approx(NORTH - 5)   # px * 0.5 m, y flipped
    assert row.elevation == 3.0                                       # DEM row 3 at y = NORTH - 6 (2 m pixels)
    assert row.canopy_height == pytest.approx(10.5)                   # CHM col 42 / 4
    assert row.veg_class == "tree" and row.z_elevation == pytest.approx(1.5) and row.marsh_dist == 25.0
    assert (row.site, row.data_year) == ("aa", 2025)
    assert "tile" not in kept.columns and "site_id" not in kept.columns   # box columns only; site_id is the tracker's
    assert list(kept.columns) == ["xmin", "ymin", "xmax", "ymax", "label", "score", "elevation", "canopy_height",
                                  "veg_class", "z_elevation", "marsh_dist", "site", "data_year"]
    on_disk = pd.read_csv(out)
    assert list(on_disk.columns) == list(kept.columns) and "reason" not in on_disk.columns
    assert pd.read_csv(tmp_path / "all.csv").reason.fillna("").tolist() == ["", "marsh"]  # "" round-trips as NaN


def test_without_rasters_or_datums(inputs):
    kept, counts = georeference_site_year(inputs["raw"], inputs["tile"], "zz", 2025, datums={"aa": (0.0, 2.0)})
    assert counts == {"kept": 2} and "elevation" not in kept.columns
    assert kept.z_elevation.isna().all() and kept.marsh_dist.isna().all() and kept.site.tolist() == ["zz", "zz"]


def test_run_site_years_serial_and_parallel(inputs):
    jobs = [{"raw": inputs["raw"], "tile": inputs["tile"], "site": "aa", "year": y, "dem": inputs["dem"], "chm": inputs["chm"],
                 "datums": {"aa": (0.0, 2.0)}, "rules": inputs["rules"]} for y in (2024, 2025)]
    serial = run_site_years(jobs, workers=1)
    parallel = run_site_years(jobs, workers=2)
    pd.testing.assert_frame_equal(serial, parallel)
    assert serial.year.tolist() == [2024, 2025] and serial.n_kept.tolist() == [1, 1] and serial.marsh.tolist() == [1, 1]


def test_missing_chm_raises_file_not_found(inputs):
    import rasterio
    with pytest.raises(rasterio.errors.RasterioIOError):
        georeference_site_year(inputs["raw"], inputs["tile"], "aa", 2025, chm=inputs["dem"] + ".missing")


def test_built_in_datums_cover_deal_island(inputs):
    kept, _ = georeference_site_year(inputs["raw"], inputs["tile"], "di", 2026, dem=inputs["dem"])
    assert kept.z_elevation.notna().all()


def test_other_utm_zone_end_to_end(tmp_path):
    """A flight in UTM 17N: the boxes take the ortho's CRS, rasters in that CRS are read, and a marsh layer stored
    in lon/lat is reprojected (this used to give NaN elevation and Z* silently, everything assumed EPSG:32618)."""
    z17 = "EPSG:32617"
    tile = make_raster(tmp_path / "tile.tif", np.zeros((3, 80, 100), np.uint8), crs=z17)
    dem = make_raster(tmp_path / "dem.tif", np.tile(np.arange(20, dtype=np.float32)[:, None], (1, 25)), res=2.0, crs=z17)
    chm = make_raster(tmp_path / "chm.tif", np.tile((np.arange(100, dtype=np.float32) / 4)[None, :], (80, 1)), crs=z17)
    marsh = tmp_path / "marsh.shp"
    gpd.GeoDataFrame(geometry=[box(WEST, NORTH - 5, WEST + 5, NORTH)], crs=z17).to_crs(4326).to_file(marsh)
    raw = box_df([(40, 10, 44, 14), (2, 2, 6, 6)], label="Alive", score=0.9)
    kept, counts = georeference_site_year(raw, tile, "aa", 2025, dem=dem, chm=chm, datums={"aa": (0.0, 2.0)},
                                          rules=[{"kind": "marsh", "reason": "marsh", "layer": (str(marsh), "polygon", None)}])
    assert counts == {"kept": 1, "marsh": 1}
    row = kept.iloc[0]
    assert row.elevation == 3.0 and row.canopy_height == pytest.approx(10.5) and row.z_elevation == pytest.approx(1.5)


def test_geographic_ortho_is_refused(tmp_path):
    tile = make_raster(tmp_path / "tile.tif", np.zeros((3, 10, 10), np.uint8), res=0.0001, west=-75.5, north=38.0,
                       crs="EPSG:4326")
    with pytest.raises(ValueError, match="geographic CRS"):
        georeference_site_year(box_df([(1, 1, 3, 3)]), tile, "aa", 2025)
