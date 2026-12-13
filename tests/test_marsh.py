"""Stage 3c — marsh filter: a crown is a marsh prediction when its WHOLE box lies in mapped marsh (polygon or raster);
boxes overhanging the marsh edge stay. Tracked trees are dropped whole when >= min_frac of their detections are marsh."""

import geopandas as gpd
import numpy as np
import pandas as pd
from conftest import CRS, NORTH, WEST, box_df, make_raster
from shapely.geometry import box

from Treedetect.marsh import flag_sites, marsh_flags, marsh_trees
from Treedetect.utils import removemarsh


def _boxes():
    return box_df([(WEST + 2, NORTH - 8, WEST + 8, NORTH - 2),    # fully inside the 10 x 10 marsh square
                   (WEST + 5, NORTH - 8, WEST + 15, NORTH - 2),   # overhangs the east edge -> stays
                   (WEST + 20, NORTH - 8, WEST + 25, NORTH - 2)], # outside
                  label=["Dead", "Alive", "Alive"])


def test_polygon_layer(tmp_path):
    shp = tmp_path / "marsh.shp"
    gpd.GeoDataFrame(geometry=[box(WEST, NORTH - 10, WEST + 10, NORTH)], crs=CRS).to_file(shp)
    assert marsh_flags(_boxes(), (str(shp), "polygon", None)).tolist() == [True, False, False]


def test_raster_layer_tests_corners_and_centre(tmp_path):
    arr = np.zeros((40, 40), np.uint8)
    arr[:10, :10] = 1  # marsh where pixel == 1: the 10 x 10 m square at the top-left, 1 m pixels
    ras = make_raster(tmp_path / "marsh.tif", arr, res=1.0)
    assert marsh_flags(_boxes(), (ras, "raster_eq", 1)).tolist() == [True, False, False]
    # a distance-to-marsh raster: marsh where distance == 0
    dist = make_raster(tmp_path / "dist.tif", np.where(arr == 1, 0.0, 5.0).astype(np.float32), res=1.0)
    assert marsh_flags(_boxes(), (dist, "raster_eq", 0.0)).tolist() == [True, False, False]


def test_flag_sites_and_marsh_trees(tmp_path):
    shp = tmp_path / "marsh.shp"
    gpd.GeoDataFrame(geometry=[box(WEST, NORTH - 10, WEST + 10, NORTH)], crs=CRS).to_file(shp)
    layers = {"aa": (str(shp), "polygon", None)}
    comb = pd.concat([_boxes().assign(site_id="aa", tree_id=["t0", "t1", "t2"], year=2020),
                      _boxes().assign(site_id="aa", tree_id=["t0", "t1", "t2"], year=2021),  # t2 moved into the marsh below
                      _boxes().assign(site_id="zz", tree_id=["u0", "u1", "u2"], year=2020)],  # no layer -> False
                     ignore_index=True)
    comb.loc[(comb.tree_id == "t2") & (comb.year == 2021), ["xmin", "xmax"]] = [WEST + 2, WEST + 7]
    flags = flag_sites(comb, layers)
    assert flags.tolist() == [True, False, False, True, False, True, False, False, False]
    assert marsh_trees(comb, layers, min_frac=0.5) == {("aa", "t0"), ("aa", "t2")}
    assert marsh_trees(comb, layers, min_frac=1.0) == {("aa", "t0")}


def test_removemarsh_agrees_with_marsh_flags(tmp_path):
    """The legacy polygon-only helper applies the same whole-box rule."""
    shp = tmp_path / "marsh.shp"
    gpd.GeoDataFrame(geometry=[box(WEST, NORTH - 10, WEST + 10, NORTH)], crs=CRS).to_file(shp)
    kept = removemarsh(str(shp), tile_path=None, df=_boxes())
    assert kept.label.tolist() == ["Alive", "Alive"] and len(kept) == 2


def test_raster_layer_in_another_crs(tmp_path):
    """Box points are transformed into the raster's CRS before sampling."""
    from pyproj import Transformer
    arr = np.zeros((40, 40), np.uint8)
    arr[:10, :10] = 1
    to17 = Transformer.from_crs(CRS, "EPSG:32617", always_xy=True)
    w17, n17 = to17.transform(WEST, NORTH)
    ras = make_raster(tmp_path / "marsh17.tif", arr, res=1.0, west=w17, north=n17, crs="EPSG:32617")
    inside = box_df([(WEST + 4, NORTH - 6, WEST + 6, NORTH - 4)])
    far = box_df([(WEST + 30, NORTH - 32, WEST + 32, NORTH - 30)])
    assert marsh_flags(inside, (ras, "raster_eq", 1)).tolist() == [True]
    assert marsh_flags(far, (ras, "raster_eq", 1)).tolist() == [False]
