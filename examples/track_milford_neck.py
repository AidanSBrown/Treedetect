"""Track crowns across three drone flights and compute annual mortality.

    uv run python examples/track_milford_neck.py

Input: examples/data/mn_{2021,2022,2023}_full.csv, the georeferenced, attributed crowns that
`treedetect predict` + `treedetect georef` produce for one site and year (Milford Neck, Delaware;
EPSG:32618; one row per detected crown, labelled Alive or Dead). No model weights or rasters needed.
"""

from pathlib import Path

from Treedetect.sites import SALMAX
from Treedetect.treetrack import build_survival_panel, convert_wide_to_long, track_trees

DATA = Path(__file__).resolve().parent / "data"
files = {year: str(DATA / f"mn_{year}_full.csv") for year in (2021, 2022, 2023)}

# 1. link crowns across flights: one row per tree, columns suffixed by year
wide = track_trees("mn", files, iou_threshold=0.3)

# 2. one row per tree per flight
long = convert_wide_to_long(wide)
long["salinity"] = SALMAX["mn"]               # site-level covariate the survival panel carries
print(f"{long.tree_id.nunique()} trees, {len(long)} tree-years")

# 3. one row per (year_start -> year_end) interval, with mortality and fall events
panel = build_survival_panel(long)

# 4. annual mortality: first deaths over alive-at-risk tree-years, per interval
alive = panel[panel.at_risk == 1]
rates = alive.groupby(["year_start", "year_end"]).agg(deaths=("first_death", "sum"),
                                                     tree_years=("interval_length", "sum"))
rates["mortality_pct_per_yr"] = (100 * rates.deaths / rates.tree_years).round(2)
print(rates.to_string())
