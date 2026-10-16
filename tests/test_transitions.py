"""Stage 5 — analysis inputs from tracked stems: the combined transitions table and the per-interval survival panel."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from conftest import CRS, NORTH, WEST
from shapely.geometry import box

from Treedetect.treetrack import build_combined_transitions, build_survival_panel

DATUMS = {"aa": (0.1, 0.6), "bb": (0.0, 1.0)}
SALMAX = {"aa": 20.0, "bb": 5.0}


def _tracked_dir(tmp_path):
    aa = pd.DataFrame({
        "tree_id": ["aa_0"] * 3 + ["aa_1"] * 2, "site_id": "aa", "year": [2019, 2020, 2021, 2019, 2020],
        "label": ["alive", "Alive", "DEAD", "Alive", "Alive"],
        "xmin": WEST + 1, "ymin": NORTH - 3, "xmax": WEST + 3, "ymax": NORTH - 1,
        "elevation": [0.35, 0.35, 0.35, -5.0, 0.6], "canopy_height": [12.0, 999.0, 8.0, 15.0, 15.0],
        "veg_class": ["tree", np.nan, np.nan, "shrub", np.nan]})
    aa.loc[aa.tree_id == "aa_1", ["xmin", "xmax"]] = [WEST + 50, WEST + 52]  # aa_1 sits inside the exclusion polygon
    bb = pd.DataFrame({"tree_id": ["bb_0"], "site_id": "bb", "year": [2020], "label": ["Dead"],
                       "xmin": WEST, "ymin": NORTH, "xmax": WEST + 1, "ymax": NORTH - 1,
                       "elevation": [0.5], "canopy_height": [20.0], "veg_class": ["tree"]})
    d = tmp_path / "tracked"
    d.mkdir()
    aa.to_csv(d / "aa_tracked_trees.csv", index=False)
    bb.to_csv(d / "bb_tracked_trees.csv", index=False)
    shp = tmp_path / "exclusions.shp"
    gpd.GeoDataFrame({"exclu_yr": [2020]}, geometry=[box(WEST + 45, NORTH - 10, WEST + 60, NORTH)], crs=CRS).to_file(shp)
    return str(d), str(shp)


def test_build_combined_transitions(tmp_path):
    tracked, shp = _tracked_dir(tmp_path)
    out = tmp_path / "combined.csv"
    comb = build_combined_transitions(tracked, DATUMS, SALMAX, exclusions_shp=shp, keep_columns=["tree_id", "year", "label"],
                                      output_path=str(out))
    assert comb.label.tolist() == ["Alive", "Alive", "Dead", "Alive", "Dead"]  # title-cased; aa_1 2020 dropped (>= exclu_yr)
    aa0 = comb[comb.tree_id == "aa_0"]
    assert aa0.z_elevation.tolist() == pytest.approx([(0.35 - 0.1) / 0.5] * 3)
    assert np.isnan(aa0.canopy_height.iloc[1])  # 999 m sentinel clipped
    assert aa0.veg_class.iloc[0] == "tree" and aa0.veg_class.iloc[2] == "shrub"  # kept; 8 m -> shrub
    assert pd.isna(aa0.veg_class.iloc[1])  # no valid height -> left unfilled
    assert np.isnan(comb[comb.tree_id == "aa_1"].elevation.iloc[0])  # -5 m clipped
    assert comb.salinity.tolist() == [20.0] * 4 + [5.0]
    assert pd.read_csv(out).columns.tolist() == ["tree_id", "year", "label"]  # slimmed on disk, full in memory
    assert "salinity" in comb.columns


def test_missing_exclusions_is_skipped(tmp_path, capsys):
    tracked, _ = _tracked_dir(tmp_path)
    comb = build_combined_transitions(tracked, DATUMS, SALMAX, exclusions_shp=str(tmp_path / "nope.shp"))
    assert len(comb) == 6 and "MISSING" in capsys.readouterr().out


def _panel():
    rows = [("P", 2019, "Alive"), ("P", 2020, "Alive"), ("P", 2021, "Dead"), ("P", 2023, "Alive"),   # fall: Dead->Alive, dt 2
            ("Q", 2019, "Dead"), ("Q", 2020, "Alive"),                                               # dt 1 -> flicker, no fall
            ("R", 2019, "Alive"), ("R", 2020, "Dead"), ("R", 2021, "Alive"), ("R", 2022, "Dead")]    # dies twice
    comb = pd.DataFrame(rows, columns=["tree_id", "year", "label"])
    for col, val in {"site_id": "aa", "xmin": 0, "xmax": 2, "ymin": 0, "ymax": 2, "z_elevation": 1.5, "salinity": 20.0}.items():
        comb[col] = val
    return comb


def test_survival_panel_events_and_censoring(tmp_path):
    panel = build_survival_panel(_panel(), output_path=str(tmp_path / "panel.csv"))
    assert len(panel) == 7 and panel.columns.tolist()[:6] == ["site_id", "tree_id", "year_start", "year_end", "interval_length", "start_state"]
    p = panel.set_index(["tree_id", "year_start"])
    assert p.loc[("P", 2020), "mortality_event"] == 1 and p.loc[("P", 2019), "mortality_event"] == 0
    assert p.loc[("P", 2021), "fall_event"] == 1 and p.loc[("P", 2021), "interval_length"] == 2   # the stringent fall rule
    assert p.loc[("Q", 2019), "fall_event"] == 0                                                   # dt == 1 is not a fall
    # R flickers Dead -> Alive -> Dead: two raw mortality events, one first death, no risk after it
    assert p.loc[("R", 2019), ["mortality_event", "first_death", "at_risk"]].tolist() == [1, 1, 1]
    assert p.loc[("R", 2021), ["mortality_event", "first_death", "at_risk"]].tolist() == [1, 0, 0]
    assert p.loc[("P", 2019), "at_risk"] == 1 and p.loc[("P", 2021), "at_risk"] == 0
    assert np.isnan(p.loc[("P", 2019), "marsh_dist"])  # absent column -> NaN, column still present
    assert (tmp_path / "panel.csv").exists()
