"""Stage 4 — multi-year tracking: IoU / IoMin matching with a running-mean anchor, new recruits, wide -> long."""

import os

import numpy as np
import pandas as pd
import pytest
from conftest import REPO

from Treedetect.treetrack import convert_wide_to_long, discover_site_files, process_site, track_trees, update_anchor


def test_update_anchor_is_running_mean():
    assert update_anchor([0, 0, 10, 10], [2, 2, 12, 12], n_obs=1) == [1, 1, 11, 11]
    assert update_anchor([1, 1, 11, 11], [4, 4, 14, 14], n_obs=2) == [2, 2, 12, 12]


def test_track_trees_synthetic(yearly_site):
    """2019: T0 at (0,0,10,10), T1 at (100,100,110,110).
    2020: T0 shifted by 1 px (IoU 0.68 -> standard match); a small Dead box inside T1 (IoU 0.36 but IoMin 1,
          alive->dead containment match); a new crown at (200,200) -> recruit aa_2.
    2021: T0 back in place; T1 unseen; the recruit shifted by 1 px."""
    wide = track_trees("aa", yearly_site)
    assert wide.tree_id.tolist() == ["aa_0", "aa_1", "aa_2"]
    assert wide.set_index("tree_id").label_2020.tolist() == ["Alive", "Dead", "Alive"]
    assert pd.isna(wide.set_index("tree_id").loc["aa_1", "label_2021"])
    assert wide.set_index("tree_id").loc["aa_2", "xmin_2021"] == 201
    assert not any(c.startswith("anchor") or c == "n_obs" for c in wide.columns)

    long = convert_wide_to_long(wide)
    assert len(long) == 7 and long.columns.tolist()[:2] == ["tree_id", "site_id"]
    assert sorted(long.year.unique()) == [2019, 2020, 2021]
    assert long[long.tree_id == "aa_1"].label.tolist() == ["Alive", "Dead"]


def test_containment_rule_catches_what_a_strict_iou_misses(yearly_site):
    """At iou_threshold 0.9 the 1 px shift of T0 fails the IoU test, but IoMin (0.81) > 0.5 still matches it,
    so no spurious recruit appears: 3 trees either way."""
    strict = track_trees("aa", {y: yearly_site[y] for y in (2019, 2020)}, iou_threshold=0.9)
    assert len(strict) == 3 and strict.label_2020.notna().all()


def test_convert_wide_to_long_cleans_names():
    wide = pd.DataFrame({"tree_id": ["s_0"], "site_id": ["s"], "label_2019": ["alive"], "z-elevation_2019": [1.5],
                         "label_2020": [np.nan], "z-elevation_2020": [np.nan]})
    long = convert_wide_to_long(wide)
    assert long.year.tolist() == [2019] and long.label.tolist() == ["Alive"] and long.z_elevation.tolist() == [1.5]


def test_convert_wide_to_long_drops_per_year_copies_of_base_columns():
    """Yearly files that already carry site_id (e.g. from utils.z_elevation) must not yield a duplicate column."""
    wide = pd.DataFrame({"tree_id": ["s_0"], "site_id": ["s"], "label_2019": ["Alive"], "site_id_2019": ["s"],
                         "label_2020": ["Dead"], "site_id_2020": ["s"]})
    long = convert_wide_to_long(wide)
    assert long.columns.tolist() == ["tree_id", "site_id", "label", "year"] and long.year.tolist() == [2019, 2020]


def test_discover_site_files_layouts(tmp_path):
    for name in ("pc_2019.csv", "pc_2020_full.csv", "notes.txt"):
        (tmp_path / name).touch()
    (tmp_path / "mn").mkdir()
    (tmp_path / "mn" / "mn_2021_full.csv").touch()
    found = discover_site_files(str(tmp_path))
    assert {s: sorted(y) for s, y in found.items()} == {"pc": [2019, 2020], "mn": [2021]}
    assert found["mn"][2021].endswith(os.path.join("mn", "mn_2021_full.csv"))


def test_process_site_writes_long_csv(yearly_site, tmp_path):
    site, path, n = process_site("aa", yearly_site, str(tmp_path))
    assert (site, n) == ("aa", 7) and path.endswith("aa_tracked_trees.csv")
    assert pd.read_csv(path).columns.tolist()[:2] == ["tree_id", "site_id"]


@pytest.mark.slow
def test_tracker_regression_mn_2021_2023():
    """The example mn 2021-2023 flights (examples/data) must track exactly as recorded in
    tests/fixtures/mn_2021_2023_tracked_long.csv (generated with the tracker at commit c8bb45d).
    Any change to the matching rules or their order shows up here as a diff."""
    files = {y: str(REPO / "examples" / "data" / f"mn_{y}_full.csv") for y in (2021, 2022, 2023)}
    long = convert_wide_to_long(track_trees("mn", files))
    got = long[["tree_id", "site_id", "year", "label", "xmin", "ymin", "xmax", "ymax"]].round(3).reset_index(drop=True)
    want = pd.read_csv(REPO / "tests" / "fixtures" / "mn_2021_2023_tracked_long.csv")
    pd.testing.assert_frame_equal(got, want, check_dtype=False)


def test_example_script_runs():
    """examples/track_milford_neck.py runs end to end and reports the per-interval mortality table."""
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(REPO / "examples" / "track_milford_neck.py")], capture_output=True, text=True,
                       check=False, env={"PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr[-2000:]
    assert "1945 trees, 3048 tree-years" in r.stdout and "mortality_pct_per_yr" in r.stdout
