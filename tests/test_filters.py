"""Stage 3d — per-detection filters (marsh, girdled plots, drawn areas) applied before tracking."""

import geopandas as gpd
import pytest
from conftest import CRS, NORTH, WEST, box_df
from shapely.geometry import box

from Treedetect.filters import filter_counts, filter_predictions, rule_hits


@pytest.fixture
def layers(tmp_path):
    marsh = tmp_path / "marsh.shp"
    gpd.GeoDataFrame(geometry=[box(WEST, NORTH - 10, WEST + 10, NORTH)], crs=CRS).to_file(marsh)
    excl = tmp_path / "exclusions.shp"
    gpd.GeoDataFrame({"exclu_yr": [2021, 2019]},
                     geometry=[box(WEST + 20, NORTH - 10, WEST + 30, NORTH), box(WEST + 40, NORTH - 10, WEST + 50, NORTH)],
                     crs=CRS).to_file(excl)
    return {"marsh": (str(marsh), "polygon", None), "excl": str(excl)}


def _crowns():
    return box_df([(WEST + 2, NORTH - 8, WEST + 8, NORTH - 2),     # 0 inside marsh
                   (WEST + 5, NORTH - 8, WEST + 15, NORTH - 2),    # 1 overhangs the marsh edge -> kept
                   (WEST + 22, NORTH - 8, WEST + 28, NORTH - 2),   # 2 in the plot girdled from 2021
                   (WEST + 42, NORTH - 8, WEST + 48, NORTH - 2),   # 3 in the plot girdled from 2019
                   (WEST + 60, NORTH - 8, WEST + 66, NORTH - 2)],  # 4 clear
                  label=["Dead", "Alive", "Alive", "Alive", "Alive"], score=0.9)


def test_rules_in_order_with_first_reason_winning(layers):
    rules = [{"kind": "marsh", "reason": "marsh", "layer": layers["marsh"]},
             {"kind": "exclusion_from_year", "reason": "girdled", "layer": layers["excl"]}]
    out = filter_predictions(_crowns(), rules, year=2020)
    assert out.reason.tolist() == ["marsh", "", "", "girdled", ""]   # plot 2 only from 2021
    assert out.kept.tolist() == [False, True, True, False, True]
    assert filter_counts(out) == {"kept": 3, "marsh": 1, "girdled": 1}
    out = filter_predictions(_crowns(), rules, year=2021)
    assert out.reason.tolist() == ["marsh", "", "girdled", "girdled", ""]


def test_no_rules_keeps_everything():
    out = filter_predictions(_crowns(), [], year=2020)
    assert out.kept.all() and list(out.index) == [0, 1, 2, 3, 4]


def test_centre_within_with_year_range(layers):
    rule = {"kind": "centre_within", "reason": "drawn", "layer": layers["excl"], "years": range(2019, 2026)}
    assert rule_hits(_crowns(), rule, year=2025).tolist() == [False, False, True, True, False]
    assert not rule_hits(_crowns(), rule, year=2026).any()     # outside the rule's years
    rule.pop("years")
    assert rule_hits(_crowns(), rule, year=2026).tolist() == [False, False, True, True, False]


def test_exclusion_needs_a_year_and_unknown_kind_is_an_error(layers):
    with pytest.raises(ValueError):
        rule_hits(_crowns(), {"kind": "exclusion_from_year", "reason": "g", "layer": layers["excl"]})
    with pytest.raises(ValueError):
        rule_hits(_crowns(), {"kind": "nope", "reason": "x", "layer": None}, year=2020)


def test_box_exact_and_box_intersects_with_years_and_query(tmp_path):
    """A reviewed flight's deleted boxes (box_exact, that year) and earlier detections of the same crowns
    (box_intersects, other years), restricted to one site with a query on the layer's attributes."""
    review = tmp_path / "deleted.shp"
    crowns = _crowns()
    gpd.GeoDataFrame({"site": ["aa", "zz"]},
                     geometry=[box(WEST + 60, NORTH - 8, WEST + 66, NORTH - 2),     # crown 4 exactly
                               box(WEST + 22, NORTH - 8, WEST + 28, NORTH - 2)],    # crown 2 exactly, other site
                     crs=CRS).to_file(review)
    exact = {"kind": "box_exact", "reason": "manual_fp", "layer": str(review), "years": [2026], "query": "site == 'aa'"}
    assert rule_hits(crowns, exact, year=2026).tolist() == [False, False, False, False, True]
    assert not rule_hits(crowns, exact, year=2025).any()
    exact.pop("query")
    assert rule_hits(crowns, exact, year=2026).tolist() == [False, False, True, False, True]

    shifted = crowns.copy()
    shifted[["xmin", "xmax"]] += 2.0                     # an earlier flight: same crowns, 2 m east
    overlap = {"kind": "box_intersects", "reason": "manual_fp_overlap", "layer": str(review), "years": range(2018, 2026)}
    assert rule_hits(shifted, overlap, year=2025).tolist() == [False, False, True, False, True]
    assert not rule_hits(shifted, overlap, year=2026).any()
    touching = crowns.copy()
    touching[["xmin", "xmax"]] += 6.0                    # shares an edge only: no area -> not a hit
    assert not rule_hits(touching, overlap, year=2025).any()
    assert not rule_hits(crowns, {**overlap, "query": "site == 'nobody'"}, year=2025).any()
