"""Stage 3b — per-crown attributes: elevation (DEM), canopy height (CHM/DSM), marsh distance, shrub class, Z*,
canopy condition (FCC), and the preprocess() chain that applies them."""

import numpy as np
import pandas as pd
import pytest
from conftest import NORTH, WEST, box_df, make_raster

from Treedetect.fcc import add_fcc_to_csv
from Treedetect.utils import classify_shrub, getelevation, height_from_chm, marsh_distance, preprocess, z_elevation


def _box_at(x, y, half=1.0):
    return (x - half, y - half, x + half, y + half)


def test_getelevation_reads_centre_pixel(dem):
    # DEM pixels are 2 m; value = row index. Centre (WEST+9, NORTH-7) -> row 3; (WEST+11, NORTH-11) -> row 5 col 5 = nodata
    df = getelevation(dem, df=box_df([_box_at(WEST + 9, NORTH - 7), _box_at(WEST + 11, NORTH - 11), _box_at(WEST + 999, NORTH - 7)]))
    assert df.elevation.tolist()[0] == 3.0
    assert np.isnan(df.elevation.iloc[1])  # nodata -> NaN
    assert np.isnan(df.elevation.iloc[2])  # off the raster -> NaN
    assert "xmin_proj" not in df.columns  # scratch columns cleaned up


def test_height_from_chm_reads_point_value(chm):
    # CHM value = column index / 4 at 0.5 m: centre x = WEST + 20.25 -> col 40 -> 10.0 m
    df = height_from_chm(chm, df=box_df([_box_at(WEST + 20.25, NORTH - 10)]))
    assert df.canopy_height.iloc[0] == pytest.approx(10.0)


@pytest.mark.filterwarnings("ignore:Setting nodata to -999")   # expected: this raster declares no nodata on purpose
def test_height_from_chm_missing_is_nan(tmp_path):
    """Off the raster, or on an undeclared float32 nodata sentinel (pc 2019/2025 DSMs): NaN, not 0 or -3.4e38."""
    arr = np.full((10, 10), 7.0, np.float32)
    arr[0, 0] = -3.4028235e38  # the pc 2019/2025 sentinel, nodata not declared
    chm = make_raster(tmp_path / "chm.tif", arr)
    df = height_from_chm(chm, df=box_df([_box_at(WEST + 0.25, NORTH - 0.25), _box_at(WEST + 999, NORTH - 999)]))
    assert df.canopy_height.isna().all()


def test_marsh_distance_reads_point_value(tmp_path):
    dist = make_raster(tmp_path / "dtm.tif", np.tile(np.arange(100, dtype=np.float32)[None, :], (80, 1)))
    df = marsh_distance(dist, df=box_df([_box_at(WEST + 20.25, NORTH - 10)]))
    assert df.marsh_dist.iloc[0] == 40.0


def test_marsh_distance_off_raster_is_nan(tmp_path):
    """Off the raster: NaN, not 0 (0 would read as 'in the marsh')."""
    dist = make_raster(tmp_path / "dtm.tif", np.ones((10, 10), np.float32))
    df = marsh_distance(dist, df=box_df([_box_at(WEST + 999, NORTH - 999)]))
    assert np.isnan(df.marsh_dist.iloc[0])


def test_classify_shrub_threshold():
    df = classify_shrub(df=pd.DataFrame({"canopy_height": [12.0, 9.99, 10.0, -1.0, np.nan]}))
    assert df.veg_class.tolist() == ["tree", "shrub", "tree", "unknown", "unknown"]
    df = classify_shrub(df=pd.DataFrame({"canopy_height": [3.0]}), shrub_height_threshold=2)
    assert df.veg_class.tolist() == ["tree"]


def test_z_elevation_uses_site_datums():
    """Z* = (elev - MSL) / (MHW - MSL) with the NAVD88 datums; mn = (0.065, 0.648) after the 2026-10-15 fix."""
    df = z_elevation(site="mn", df=pd.DataFrame({"elevation": [0.065, 0.648, 1.0]}))
    assert df.z_elevation.tolist() == pytest.approx([0.0, 1.0, (1.0 - 0.065) / (0.648 - 0.065)])
    assert df.site_id.tolist() == ["mn"] * 3
    for site, (msl, mhw) in {"pc": (0.077, 0.633), "ms": (0.112, 0.371), "mb": (0.112, 0.371), "gi": (0.099, 0.438)}.items():
        assert z_elevation(site=site, df=pd.DataFrame({"elevation": [mhw]})).z_elevation.iloc[0] == pytest.approx(1.0), site


def test_z_elevation_with_explicit_datums():
    """datums={site: (MSL, MHW)} overrides the built-in table; unknown sites are an error, not silent NaN."""
    df = z_elevation(site="xx", df=pd.DataFrame({"elevation": [0.5, 1.0]}, index=[7, 9]), datums={"xx": (0.0, 0.5)})
    assert df.z_elevation.tolist() == [1.0, 2.0] and df.site_id.tolist() == ["xx", "xx"] and df.index.tolist() == [0, 1]
    with pytest.raises(KeyError):
        z_elevation(site="pc", df=pd.DataFrame({"elevation": [0.5]}), datums={"xx": (0.0, 0.5)})


def test_z_elevation_on_a_filtered_slice():
    """Regression: a non-contiguous index (a filtered slice) used to yield all-NaN Z*."""
    full = pd.DataFrame({"elevation": [1.0, 2.0, 3.0, 4.0]})
    df = z_elevation(site="gi", df=full[full.elevation > 2.0])
    assert df.z_elevation.notna().all() and len(df) == 2


def test_fcc_scores_green_crowns_higher(tmp_path):
    rgb = np.zeros((3, 80, 100), np.uint8)
    rgb[:, :, :50] = 90  # grey half (VDVI ~ 0)
    rgb[0, :, 50:], rgb[1, :, 50:], rgb[2, :, 50:] = 60, 180, 60  # green half
    tile = make_raster(tmp_path / "rgb.tif", rgb)
    df = box_df([_box_at(WEST + 37.5, NORTH - 20, 5), _box_at(WEST + 12.5, NORTH - 20, 5)], label=["Alive", "Dead"])
    out = add_fcc_to_csv(tile, df=df, output_csv=str(tmp_path / "fcc.csv"))
    assert out.fcc_score.iloc[0] == 1.0 and out.fcc_score.iloc[1] == 0.0
    assert (tmp_path / "fcc.csv").exists()


def test_preprocess_chain(tmp_path, dem, chm):
    dist = make_raster(tmp_path / "dtm.tif", np.full((80, 100), 33.0, np.float32))
    csv = tmp_path / "boxes.csv"
    box_df([_box_at(WEST + 20.25, NORTH - 7)], label="Alive").to_csv(csv, index=False)
    out = tmp_path / "full.csv"
    preprocess(str(csv), chm_path=chm, dtm_path=dist, dem=dem, site="gi", outpath=str(out))
    df = pd.read_csv(out)
    assert df.elevation.iloc[0] == 3.0 and df.canopy_height.iloc[0] == pytest.approx(10.0) and df.marsh_dist.iloc[0] == 33.0
    assert df.veg_class.iloc[0] == "tree" and df.z_elevation.iloc[0] == pytest.approx((3.0 - 0.099) / (0.438 - 0.099))
    assert pd.read_csv(csv).shape[1] == 5  # outpath given -> the input CSV is left alone


def test_z_elevation_covers_every_site_with_datums():
    """Deal Island (di) has datums in Treedetect.sites, so it gets Z* (it used to come back NaN)."""
    from Treedetect.sites import DATUMS
    for site, (msl, mhw) in DATUMS.items():
        assert z_elevation(site=site, df=pd.DataFrame({"elevation": [mhw]})).z_elevation.iloc[0] == pytest.approx(1.0), site
    with pytest.raises(KeyError, match="no datums"):
        z_elevation(site="zz", df=pd.DataFrame({"elevation": [1.0]}))


def test_missing_raster_is_a_clear_error(tmp_path):
    """A wrong raster path raises instead of printing and returning None (which surfaced later as an AttributeError)."""
    import rasterio
    df = box_df([_box_at(WEST + 5, NORTH - 5)])
    for fn in (height_from_chm, marsh_distance):
        with pytest.raises(rasterio.errors.RasterioIOError):
            fn(str(tmp_path / "missing.tif"), df=df.copy())


def test_getelevation_tolerates_missing_boxes(dem):
    df = box_df([_box_at(WEST + 9, NORTH - 7)])
    df.loc[1] = [np.nan, np.nan, np.nan, np.nan, "Alive"]
    out = getelevation(dem, df=df)
    assert out.elevation.iloc[0] == 3.0 and np.isnan(out.elevation.iloc[1])
