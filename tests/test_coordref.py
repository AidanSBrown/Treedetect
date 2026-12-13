"""Stage 3a — georeferencing: pixel boxes -> EPSG:32618 boxes against the tile's bounds."""

import geopandas as gpd
import pandas as pd
import pytest
from conftest import NORTH, WEST, box_df

from Treedetect.coordref import geo_convert, geoboxbounds, get_bounds, get_size
from Treedetect.utils import csvannotoshp


def test_bounds_and_size(rgb_tile):
    assert get_size(rgb_tile) == (100, 80)
    b = get_bounds(rgb_tile)
    assert (b.left, b.bottom, b.right, b.top) == (WEST, NORTH - 40, WEST + 50, NORTH)


def test_geo_convert_matches_closed_form(rgb_tile):
    """x = west + px * gsd; y = north - py * gsd (image rows count down from the top), so ymin > ymax."""
    df = geo_convert(dataframe=box_df([(10, 20, 30, 50), (0, 0, 100, 80)]), image_path=rgb_tile)
    assert df.loc[0, ["xmin", "ymin", "xmax", "ymax"]].tolist() == pytest.approx(
        [WEST + 5, NORTH - 10, WEST + 15, NORTH - 25])
    assert df.loc[1, ["xmin", "ymin", "xmax", "ymax"]].tolist() == pytest.approx(
        [WEST, NORTH, WEST + 50, NORTH - 40])


def test_geo_convert_from_csv_coerces_text(rgb_tile, tmp_path):
    p = tmp_path / "px.csv"
    pd.DataFrame({"xmin": ["10"], "ymin": ["20"], "xmax": ["30"], "ymax": ["x"], "label": ["Alive"]}).to_csv(p, index=False)
    df = geo_convert(csv_file=str(p), image_path=rgb_tile)
    assert df.loc[0, "xmin"] == pytest.approx(WEST + 5)
    assert pd.isna(df.loc[0, "ymax"])  # non-numeric -> NaN, later dropped by the detection/attribute steps


def test_geoboxbounds_single_box_is_unflipped(rgb_tile):
    """The per-box helper returns raster-space y (bottom-up); geo_convert adds the flip."""
    assert geoboxbounds((10, 20, 30, 50), rgb_tile) == pytest.approx((WEST + 5, NORTH - 40 + 10, WEST + 15, NORTH - 40 + 25))


def test_csv_to_shapefile_roundtrip(tmp_path):
    out = tmp_path / "boxes.shp"
    csvannotoshp(df=box_df([(WEST + 1, NORTH - 1, WEST + 3, NORTH - 3)], label="Dead"), output_path=str(out))
    g = gpd.read_file(out)
    assert len(g) == 1 and g.crs.to_epsg() == 32618
    assert g.geometry.iloc[0].bounds == pytest.approx((WEST + 1, NORTH - 3, WEST + 3, NORTH - 1))


def test_geo_convert_requires_the_image():
    with pytest.raises(ValueError, match="image_path"):
        geo_convert(dataframe=box_df([(0, 0, 1, 1)]))
