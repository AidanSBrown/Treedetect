"""Track crowns across three drone flights, compute annual mortality, and build the Markov community model.

    uv run python examples/track_milford_neck.py

Input: examples/data/mn_{2021,2022,2023}_full.csv, the georeferenced, attributed crowns that
`treedetect predict` + `treedetect georef` produce for one site and year (Milford Neck, Delaware;
EPSG:32618; one row per detected crown, labelled Alive or Dead). No model weights or rasters needed.
"""

import tempfile
from pathlib import Path

from Treedetect.sites import DATUMS, SALMAX
from Treedetect.treetrack import (
    build_combined_transitions,
    build_survival_panel,
    canopy_opening_recruitment,
    community_table,
    convert_wide_to_long,
    track_trees,
    transition_matrix,
)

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

# 5. Markov community model: composition and raw rates per 0.25 Z* band, then annual transition probabilities
with tempfile.TemporaryDirectory() as d:
    long.drop(columns="salinity").to_csv(f"{d}/mn_tracked_trees.csv", index=False)
    comb = build_combined_transitions(d, DATUMS, SALMAX)          # Z* from the site's tidal datums
table = canopy_opening_recruitment(community_table(comb, build_survival_panel(comb), pooled=False))
print(table[["z_mid", "n_stems", "f_canopy", "f_shrub", "f_snag", "m_hazard", "fall_hazard", "recruit_rate"]]
      .round(4).to_string(index=False))
matrix = transition_matrix(table)
print(matrix[matrix.z_mid == 1.625].to_string(index=False))
