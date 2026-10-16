import glob
import os
import re

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial import cKDTree


def update_anchor(current_anchor, new_box, n_obs):
    """
    Updates the anchor box using a weighted rolling average.
    current_anchor: [xmin, ymin, xmax, ymax]
    new_box:        [xmin, ymin, xmax, ymax]
    n_obs:          Number of observations already in the anchor (before this one)
    """
    # Weighted Average: (Old * N + New) / (N + 1)
    # This ensures the anchor represents the "Center of Mass" of all sightings
    updated = []
    for i in range(4):
        new_val = (current_anchor[i] * n_obs + new_box[i]) / (n_obs + 1)
        updated.append(new_val)
    return updated

def _xyxy(boxes):
    """(n, 4) float array with corners normalised to (xmin, ymin, xmax, ymax) whatever their order."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.column_stack([np.minimum(b[:, 0], b[:, 2]), np.minimum(b[:, 1], b[:, 3]),
                            np.maximum(b[:, 0], b[:, 2]), np.maximum(b[:, 1], b[:, 3])])


def _new_tree(site_prefix, idx, row, year):
    rec = {'tree_id': f"{site_prefix}_{idx}", 'site_id': site_prefix,
           'anchor_box': [row['xmin'], row['ymin'], row['xmax'], row['ymax']],
           'anchor_label': str(row['label']).lower(), 'n_obs': 1}
    for col, val in row.items():
        rec[f"{col}_{year}"] = val
    return rec


def track_trees(site_prefix, yearly_files, iou_threshold=0.3):
    """
    Link crowns across yearly flights into per-tree records (one row per tree, columns suffixed by year).

    Every tree keeps an **anchor box**, the running mean of all its sightings, so matching is robust to
    tile-to-tile shifts. For each later year, every anchor is scored against every new box:
      - standard overlap:   IoU > ``iou_threshold``            -> score = IoU + 1
      - containment:        else IoMin > 0.5                   -> score = 0.5 + 0.1 * IoMin,
                            or 0.6 + 0.1 * IoMin when a Dead box lands on an Alive anchor (a snag is
                            smaller than the crown it was), which catches mortality and crop-size changes.
    Candidates are taken greedily by score (ties in anchor order, then new-box order), one new box per
    anchor; the anchor is updated with the running mean and relabelled 'alive' whenever an alive sighting
    is matched. Unmatched new boxes start new trees numbered on from the current count.

    The scoring is vectorised per anchor (NumPy against an xmin-sorted window of the new boxes) and is
    identical, decision for decision, to the original pairwise loop (verified on the committed mn
    2021-2023 flights and on the five-site rerun; see tests/test_tracking.py).

    Args:
        site_prefix: site id, used as the tree_id prefix (``{site}_{n}``).
        yearly_files: ``{year: csv_path}`` of per-year detections with xmin, ymin, xmax, ymax, label.
        iou_threshold: minimum IoU for a standard-overlap match.

    Returns:
        Wide DataFrame: tree_id, site_id, then every input column suffixed ``_{year}``.
    """
    if not yearly_files:
        return pd.DataFrame()

    sorted_years = sorted(yearly_files.keys())
    print(f"--- Tracking Site: {site_prefix} ---")

    first_year = sorted_years[0]
    first_df = pd.read_csv(yearly_files[first_year])
    trees = [_new_tree(site_prefix, i, row, first_year) for i, row in first_df.iterrows()]

    for year in sorted_years[1:]:
        current_df = pd.read_csv(yearly_files[year])
        new_boxes = _xyxy(current_df[['xmin', 'ymin', 'xmax', 'ymax']].to_numpy())
        new_area = (new_boxes[:, 2] - new_boxes[:, 0]) * (new_boxes[:, 3] - new_boxes[:, 1])
        new_is_dead = current_df['label'].astype(str).str.lower().str.contains('dead').to_numpy()
        # coarse spatial window: new boxes sorted by xmin; a box can only overlap an anchor if its xmin lies
        # in [anchor.xmin - widest new box, anchor.xmax]
        order = np.argsort(new_boxes[:, 0], kind='stable')
        sorted_xmin = new_boxes[order, 0]
        max_width = float((new_boxes[:, 2] - new_boxes[:, 0]).max()) if len(new_boxes) else 0.0

        scores, anchor_idx, new_idx = [], [], []
        for m_idx, tree in enumerate(trees):
            a = _xyxy(tree['anchor_box'])[0]
            lo = np.searchsorted(sorted_xmin, a[0] - max_width, side='left')
            hi = np.searchsorted(sorted_xmin, a[2], side='right')
            cand = np.sort(order[lo:hi])            # new-row order, as the pairwise loop visited them
            if len(cand) == 0:
                continue
            b = new_boxes[cand]
            iw = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
            ih = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
            inter = iw * ih
            a_area = (a[2] - a[0]) * (a[3] - a[1])
            union = a_area + new_area[cand] - inter
            iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            smaller = np.minimum(a_area, new_area[cand])
            iomin = np.divide(inter, smaller, out=np.zeros_like(inter), where=smaller > 0)

            score = np.full(len(cand), -1.0)
            standard = iou > iou_threshold
            score[standard] = iou[standard] + 1.0
            contained = ~standard & (iomin > 0.5)
            if contained.any():
                boost = contained & new_is_dead[cand] & ('alive' in tree['anchor_label'])
                score[boost] = 0.6 + iomin[boost] * 0.1
                score[contained & ~boost] = 0.5 + iomin[contained & ~boost] * 0.1
            ok = score > 0
            if ok.any():
                scores.append(score[ok])
                anchor_idx.append(np.full(int(ok.sum()), m_idx))
                new_idx.append(cand[ok])

        matched_anchor, matched_new = set(), set()
        if scores:
            scores, anchor_idx, new_idx = np.concatenate(scores), np.concatenate(anchor_idx), np.concatenate(new_idx)
            for k in np.argsort(-scores, kind='stable'):      # highest score first; ties keep (anchor, new) order
                m_idx, n_idx = int(anchor_idx[k]), int(new_idx[k])
                if m_idx in matched_anchor or n_idx in matched_new:
                    continue
                new_data = current_df.iloc[n_idx]
                tree = trees[m_idx]
                for col, val in new_data.items():
                    tree[f"{col}_{year}"] = val
                new_box = [new_data['xmin'], new_data['ymin'], new_data['xmax'], new_data['ymax']]
                tree['anchor_box'] = update_anchor(tree['anchor_box'], new_box, tree['n_obs'])
                tree['n_obs'] += 1
                if 'alive' in str(new_data['label']).lower():
                    tree['anchor_label'] = 'alive'      # an alive sighting shows the tree's true crown size
                matched_anchor.add(m_idx)
                matched_new.add(n_idx)

        for i, row in current_df[~current_df.index.isin(matched_new)].iterrows():
            trees.append(_new_tree(site_prefix, len(trees), row, year))

    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('anchor') and k != 'n_obs'} for r in trees])


def convert_wide_to_long(df):
    """
    Converts wide tracking data (xmin_2019, xmin_2020...) to long format.
    Automatically detects years and cleans column names.
    """
    # 1. Clean Column Names (Fix 'z-elevation' -> 'z_elevation')
    df.columns = df.columns.str.replace('-', '_')
    
    # 2. Detect Years dynamically
    # Look for columns ending in _YYYY
    year_pattern = re.compile(r'_(\d{4})$')
    years = sorted({int(m.group(1)) for col in df.columns if (m := year_pattern.search(col))})
    
    print(f"Detected Years: {years}")
    
    long_rows = []
    
    # Base identifiers that don't change over time
    # (Assuming site_id and tree_id are the anchors)
    base_cols = ['tree_id', 'site_id']
    
    for year in years:
        suffix = f"_{year}"
        
        # Find all columns for this specific year
        year_cols = [c for c in df.columns if c.endswith(suffix)]
        
        if not year_cols:
            continue
            
        # Create a subset for this year
        subset = df[base_cols + year_cols].copy()
        
        # Rename columns: remove suffix (e.g. 'label_2019' -> 'label'); a per-year copy of a base column
        # (e.g. site_id_2019 when the yearly files already carry site_id) is dropped, not duplicated
        rename_map = {col: col.replace(suffix, '') for col in year_cols}
        subset = subset.drop(columns=[c for c, new in rename_map.items() if new in base_cols])
        subset = subset.rename(columns={c: n for c, n in rename_map.items() if n not in base_cols})
        
        # Add explicit year column
        subset['year'] = year
        
        # Filter: Only keep rows where the tree actually existed this year.
        # We check if 'label' is not Null. 
        # (Wide format often has NaNs for years where a tree wasn't matched).
        if 'label' in subset.columns:
            subset = subset.dropna(subset=['label'])
        
        long_rows.append(subset)
        
    # 3. Concatenate
    if not long_rows:
        return pd.DataFrame()
        
    df_long = pd.concat(long_rows, ignore_index=True)
    
    # 4. Final Polish
    # Sort for the transition script
    df_long = df_long.sort_values(by=['site_id', 'tree_id', 'year'])
    
    # Standardize Label
    if 'label' in df_long.columns:
        df_long['label'] = df_long['label'].str.title()
        
    return df_long


DEFAULT_FILE_PATTERN = r'^(?P<site>.+?)_(?P<year>\d{4})(?:_full)?\.csv$'


def discover_site_files(base_dir, pattern=DEFAULT_FILE_PATTERN):
    """
    Scan base_dir for per-year detection CSVs and group them by site.

    Matches ``{site}_{YYYY}.csv`` — the ``_full`` suffix is OPTIONAL — whether the files sit
    directly in base_dir OR inside per-site subfolders, so any of these layouts work:

        base_dir/pc_2026.csv                 base_dir/pc/pc_2026_full.csv
        base_dir/pc_2026_full.csv            base_dir/Milford_Neck/Milford_Neck_2025.csv

    For a different naming convention, pass a custom ``pattern``: any regex with named groups
    ``site`` and ``year``. Returns ``{site_id: {year: filepath}}``, ready for ``track_trees``.
    """
    rx = re.compile(pattern)
    # search base_dir itself plus its immediate subfolders (flat or per-site layouts)
    roots = [base_dir] + [os.path.join(base_dir, e) for e in sorted(os.listdir(base_dir))
                          if os.path.isdir(os.path.join(base_dir, e))]
    site_files = {}
    for root in roots:
        for fname in sorted(os.listdir(root)):
            m = rx.match(fname)
            if not m:
                continue
            site_id, year = m.group('site'), int(m.group('year'))
            site_files.setdefault(site_id, {})[year] = os.path.join(root, fname)
    return site_files


def process_site(site_id, yearly_files, output_dir):
    """
    Track + reshape a single site and write {site_id}_tracked_trees.csv.
    Runs inside a worker process (see the ProcessPoolExecutor in __main__).
    """
    tracked_df = track_trees(site_id, yearly_files)
    tracked_df = convert_wide_to_long(tracked_df)
    out_path = os.path.join(output_dir, f"{site_id}_tracked_trees.csv")
    tracked_df.to_csv(out_path, index=False)
    return site_id, out_path, len(tracked_df)


def build_combined_transitions(tracked_dir, datums, salmax, shrub_h=10.0,
                               exclusions_shp=None, crs="EPSG:32618",
                               height_range=(-1, 50), elev_range=(-1, 15),
                               file_overrides=None, keep_columns=None, output_path=None):
    """
    Combine the per-site ``{site}_tracked_trees.csv`` files (the ``process_site`` outputs)
    into one long transitions table -- the analysis input ``combined_transitions_data.csv``.

    Steps, in order:
      1. concatenate every ``*_tracked_trees.csv`` in ``tracked_dir`` (site id = filename prefix);
      2. OPTIONAL girdling / experimental-plot exclusion -- drop stems inside ``exclusions_shp``
         polygons from their ``exclu_yr`` onward (skipped if the shapefile is missing);
      3. clip nodata sentinels: ``canopy_height`` outside ``height_range`` and ``elevation``
         outside ``elev_range`` become NaN;
      4. Z* = (elevation - MSL) / (MHW - MSL) from the per-site ``datums`` (MSL, MHW);
      5. fill any missing ``veg_class`` from height (< ``shrub_h`` m -> shrub, else tree);
      6. map site-max ``salinity``.

    Args:
        tracked_dir: folder of ``{site}_tracked_trees.csv`` files.
        datums: ``{site: (MSL, MHW)}`` tidal datums (m, NAVD88) for the Z* index.
        salmax: ``{site: salinity}`` site-max salinity (ppt).
        shrub_h: height cut (m) separating understory shrub from overstory tree.
        exclusions_shp: polygon shapefile with an ``exclu_yr`` field; None to skip step 2.
        file_overrides: ``{site: path}`` to read a specific file for a site instead of that
            site's ``{site}_tracked_trees.csv`` (e.g. a hand-corrected copy).
        keep_columns: if given, only these columns are written to ``output_path`` (the returned
            frame is always the full table, so ``build_survival_panel`` still sees ``salinity`` /
            ``marsh_dist``). Use it to slim the committed CSV to the columns analysis actually reads.
        output_path: if given, also write the combined table there.

    Returns:
        The full combined long DataFrame (all columns, regardless of ``keep_columns``).
    """
    file_overrides = file_overrides or {}
    frames = []
    for f in sorted(glob.glob(os.path.join(tracked_dir, "*_tracked_trees.csv"))):
        site = os.path.basename(f).split('_')[0]
        frames.append(pd.read_csv(file_overrides.get(site, f)))
    comb = pd.concat(frames, ignore_index=True)
    comb['label'] = comb['label'].astype(str).str.strip().str.title()
    comb = comb.dropna(subset=['year'])
    comb['year'] = comb['year'].astype(int)

    # (2) girdling / experimental-plot exclusion at the source
    if exclusions_shp and os.path.exists(exclusions_shp):
        shp = gpd.read_file(exclusions_shp).to_crs(crs)
        pts = gpd.GeoDataFrame(comb[['site_id', 'year']],
                               geometry=gpd.points_from_xy((comb.xmin + comb.xmax) / 2,
                                                           (comb.ymin + comb.ymax) / 2), crs=crs)
        hit = gpd.sjoin(pts, shp[['exclu_yr', 'geometry']], predicate='within', how='left')
        excl_yr = hit.groupby(hit.index)['exclu_yr'].min().reindex(comb.index)
        drop = excl_yr.notna().values & (comb['year'].values >= excl_yr.fillna(9999).values)
        rep = comb.loc[drop].groupby('site_id').size().to_dict()
        comb = comb[~drop].reset_index(drop=True)
        print(f"Girdling exclusion: dropped {int(drop.sum())} rows  {rep}")
    elif exclusions_shp:
        print(f"[!] exclusion shapefile MISSING ({exclusions_shp}) -- NO girdling exclusion applied")

    # (3) clip nodata 
    comb.loc[~comb['canopy_height'].between(*height_range), 'canopy_height'] = np.nan
    comb.loc[~comb['elevation'].between(*elev_range), 'elevation'] = np.nan

    # (4) Z* from tidal datums
    msl = comb['site_id'].map(lambda s: datums.get(s, (np.nan, np.nan))[0])
    mhw = comb['site_id'].map(lambda s: datums.get(s, (np.nan, np.nan))[1])
    comb['z_elevation'] = (comb['elevation'] - msl) / (mhw - msl)

    # (5) fill veg_class from height where it's missing/invalid
    need = ~comb.get('veg_class', pd.Series(index=comb.index, dtype=object)).isin(['tree', 'shrub'])
    fillable = need & comb['canopy_height'].notna()
    comb.loc[fillable, 'veg_class'] = np.where(comb.loc[fillable, 'canopy_height'] < shrub_h, 'shrub', 'tree')

    # (6) site-max salinity
    comb['salinity'] = comb['site_id'].map(salmax)

    if output_path:
        out = comb[keep_columns] if keep_columns else comb
        out.to_csv(output_path, index=False)
        print(f"Wrote {output_path}: {len(out)} rows x {out.shape[1]} cols, "
              f"years {comb.year.min()}-{comb.year.max()}")
    return comb


def build_survival_panel(comb, output_path=None):
    """
    Turn the combined long transitions table into a per-interval survival panel:
    one row per consecutive (year_start -> year_end) observation of each tree.

    Each interval records ``start_state`` plus the two event flags the Markov rate models fit:
      - ``mortality_event`` -- Alive at start, Dead at end;
      - ``fall_event`` -- Dead at start and Alive at end over a >1-year gap: the snag is gone and living
        vegetation now occupies its footprint (the tracker absorbs the replacement into the old id).
        This is a deliberately stringent, lower-bound rule: it needs positive replacement evidence, so
        snags that collapse and are never re-vegetated are not counted, and 1-year Dead->Alive flicker
        is ignored as detection noise.
    Start-of-interval covariates (``z_elevation``, ``salinity``, ``marsh_dist`` if present, and the
    box-center ``x``/``y``) are kept for modeling and mapping.

    Two censoring flags make the mortality rate survival-correct (a tree can only die once):
      - ``first_death`` -- 1 on each tree's FIRST ``Alive -> Dead`` interval, else 0;
      - ``at_risk`` -- 1 on Alive-start intervals up to and including that first death (the valid
        risk set); 0 on post-death "resurrection" Alive intervals.
    Mortality rates/regressions should use ``first_death`` (numerator) over ``at_risk`` exposure;
    the raw per-interval ``mortality_event`` double-counts trees that flicker Dead->Alive->Dead.

    Args:
        comb: the combined long table from ``build_combined_transitions``.
        output_path: if given, also write the panel there.

    Returns:
        The interval-level panel DataFrame.
    """
    comb = comb.copy()
    comb['x'] = (comb['xmin'] + comb['xmax']) / 2
    comb['y'] = (comb['ymin'] + comb['ymax']) / 2
    has_md = 'marsh_dist' in comb.columns
    comb = comb.sort_values(['site_id', 'tree_id', 'year'])

    rows = []
    for (site, tree), h in comb.groupby(['site_id', 'tree_id'], sort=False):
        yr, lb = h['year'].values, h['label'].values
        ze, sa = h['z_elevation'].values, h['salinity'].values
        md = h['marsh_dist'].values if has_md else np.full(len(h), np.nan)
        xx, yy = h['x'].values, h['y'].values
        for i in range(len(yr) - 1):
            dt = int(yr[i + 1] - yr[i])
            la, lbn = lb[i], lb[i + 1]
            rows.append({
                'site_id': site, 'tree_id': tree, 'year_start': int(yr[i]), 'year_end': int(yr[i + 1]),
                'interval_length': dt, 'start_state': la,
                'mortality_event': int(la == 'Alive' and lbn == 'Dead'),
                'fall_event': int(la == 'Dead' and lbn == 'Alive' and dt > 1),
                'z_elevation': ze[i], 'salinity': sa[i], 'marsh_dist': md[i], 'x': xx[i], 'y': yy[i]})
    panel = pd.DataFrame(rows)[['site_id', 'tree_id', 'year_start', 'year_end', 'interval_length',
                                'start_state', 'mortality_event', 'fall_event', 'z_elevation',
                                'salinity', 'marsh_dist', 'x', 'y']]

    # --- Censor mortality at first death (survival-correct risk set) ----------------------------
    # A tree can die (Alive -> Dead) only ONCE. A later Alive-start interval is a tracking
    # "resurrection" (an intervening Dead -> Alive misdetection) and must not contribute a second
    # death or extra at-risk exposure -- otherwise the mortality rate is inflated. `first_death`
    # flags each tree's FIRST Alive -> Dead interval; `at_risk` marks the Alive-start intervals up to
    # and including it, i.e. the valid mortality-rate risk set. All mortality-rate work should sum
    # `first_death` over `at_risk == 1` exposure, NOT the raw `mortality_event`.
    # `mortality_event`, `fall_event`, and the Dead-start intervals are left intact: the fall and
    # Markov *community* models fit per-slot transitions, not individual survival, so they are
    # unaffected by this per-tree censoring.
    panel = panel.sort_values(['site_id', 'tree_id', 'year_start']).reset_index(drop=True)
    fd = panel[panel.mortality_event == 1].groupby('tree_id')['year_start'].min()
    _fd = panel['tree_id'].map(fd)
    panel['first_death'] = ((panel.mortality_event == 1) & (panel.year_start == _fd)).astype(int)
    panel['at_risk'] = ((panel.start_state == 'Alive') & (_fd.isna() | (panel.year_start <= _fd))).astype(int)

    if output_path:
        panel.to_csv(output_path, index=False)
        print(f"Wrote {output_path}: {len(panel)} intervals "
              f"({int(panel.first_death.sum())} first-deaths vs {int(panel.mortality_event.sum())} raw Alive->Dead)")
    return panel


def diagnose_tracking(df_long):
    """
    Helper to visualize tracking continuity.
    - Shows distribution of track lengths (how many years each tree was tracked?)
    - Heatmap of presence/absence for a sample of trees to visually spot gaps."""
    # Pivot to see presence/absence matrix
    # Index=Tree, Cols=Year, Val=Label
    matrix = df_long.pivot(index=['site_id', 'tree_id'], columns='year', values='label')
    
    # 1. Calculate Track Length (Lifespan)
    lifespan = matrix.notna().sum(axis=1)
    
    print("\n--- TRACKING DIAGNOSTICS ---")
    print(f"Total Unique Trees: {len(matrix)}")
    print(f"Average Track Length: {lifespan.mean():.1f} years")
    
    # 2. Visualize Lifespans
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    sns.histplot(lifespan, discrete=True, color='teal')
    plt.title('Distribution of Track Lengths')
    plt.xlabel('Number of Years Tracked')
    plt.ylabel('Count of Trees')
    plt.xticks(range(1, len(matrix.columns) + 1))
    
    # 3. Visualize "Broken Chains" (Heatmap of first 50 trees)
    # This helps you visually spot if 2020-2024 are missing (the gap)
    plt.subplot(1, 2, 2)
    # Convert labels to numbers for heatmap: Alive=1, Dead=0.5, Missing=0
    heatmap_data = matrix.head(50).fillna('Missing')
    heatmap_num = heatmap_data.replace({'Alive': 1, 'Dead': 0.5, 'Missing': 0})
    
    sns.heatmap(heatmap_num, cmap='viridis', cbar=False, linewidths=0.1)
    plt.title('Tracking Sample (First 50 Trees)')
    plt.xlabel('Year')
    plt.ylabel('Tree ID')
    
    plt.tight_layout()
    plt.show()
    
    return matrix

# --- USAGE EXAMPLE ---
# Load your wide CSV
# df_wide = pd.read_csv('~/Desktop/Geospatial/Clean_Data/salinity_work/mn_tracked_trees_salinity.csv')

# # # # 1. Convert
# df_long = convert_wide_to_long(df_wide)

# # # # 2. Diagnose
# matrix = diagnose_tracking(df_long)

# # # 3. Save for the Transition Script
# df_long.to_csv('~/Desktop/Geospatial/Clean_Data/salinity_work/mn_tracked_salinity_long.csv', index=False)

# # combine long files for all sites into one master file for transition analysis
# files = [
#     '~/Desktop/Geospatial/Clean_Data/salinity_work/gi_tracked_salinity_long.csv',
#     '~/Desktop/Geospatial/Clean_Data/salinity_work/mn_tracked_salinity_long.csv',
#     '~/Desktop/Geospatial/Clean_Data/salinity_work/pc_tracked_salinity_long.csv',
#     '~/Desktop/Geospatial/Clean_Data/salinity_work/mb_tracked_salinity_long.csv',
#     '~/Desktop/Geospatial/Clean_Data/salinity_work/ms_tracked_salinity_long.csv'
# ]

# df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
# df.to_csv('~/Desktop/Geospatial/Clean_Data/salinity_work/combined_transitions_data.csv', index=False)

# NOTE: Main execution (loading, recruitment detection, event ratcheting, and
# exports) lives at the bottom of this file, after all helper functions
# (apply_strict_recruitment_filter, calculate_gap_dynamics, export_analysis_files)
# are defined -- see "MAIN EXECUTION" below.

def export_analysis_files(df_obs, df_events, output_dir):
    print("\n--- GENERATING ANALYSIS FILES ---")
    
    # 1. EXPORT EVENTS LIST (Simple)
    # ------------------------------------------------
    events_path = os.path.join(output_dir, "analysis_events_list.csv")
    df_events.to_csv(events_path, index=False)
    print(f"Saved Events List: {events_path}")

    # 2. GENERATE MODELING PANEL (Complex)
    # ------------------------------------------------
    # We need to map every observation to its fate in the NEXT interval.
    
    # Create a quick lookup for events
    # Key: (tree_id, year_of_observation) -> Event happened AFTER this observation
    # Note: Our event logic stored 'event_year' as the END of the interval.
    # We need to map it back to the START of the interval for modeling predictions.
    
    # Let's iterate through the robust history again to build the panel
    panel_rows = []
    
    # Group by tree again (fastest way to get intervals)
    for (site, tree), history in df_obs.groupby(['site_id', 'tree_id']):
        obs_years = history['year'].values
        obs_labels = history['label'].values
        
        # Iterate through intervals
        for i in range(len(obs_years) - 1):
            year_start = obs_years[i]
            year_end = obs_years[i+1]
            label_start = obs_labels[i]
            
            # DEFAULT OUTCOMES (Survival)
            died = 0
            fell = 0
            
            # CHECK FOR MATCHING EVENTS
            # Did an event happen at year_end?
            relevant_events = df_events[
                (df_events['tree_id'] == tree) & 
                (df_events['event_year'] == year_end)
            ]
            
            for _, ev in relevant_events.iterrows():
                if ev['event_type'] == 'Mortality':
                    died = 1
                elif ev['event_type'] == 'Fall':
                    fell = 1
            
            # ONLY Add to model if the tree was susceptible
            # (e.g., if it was already Dead at start, it can't die again, so exclude from mortality model)
            
            row = {
                'site_id': site,
                'tree_id': tree,
                'year_start': year_start,
                'year_end': year_end,
                'interval_length': year_end - year_start,
                'start_state': label_start,
                # OUTCOMES
                'mortality_event': died, # Target 1
                'fall_event': fell,      # Target 2
                # COVARIATES (from start year)
                'z_elevation': history.iloc[i]['z_elevation'],
                'salinity': history.iloc[i]['salinity'], # Ensure this col exists!
                'marsh_dist': history.iloc[i]['marsh_dist'], # Ensure this col exists!
                'x': history.iloc[i]['x_center'],
                'y': history.iloc[i]['y_center'],
                'is_recruit': history.iloc[i]['is_recruit'],
                'dist_to_nearest_snag': history.iloc[i]['dist_to_nearest_snag'],
                'local_snag_density': history.iloc[i]['local_snag_density']
            }
            
            # LOGIC: 
            # - A tree is eligible for Mortality Risk only if it starts 'Alive'
            # - A tree is eligible for Fall Risk if it starts 'Dead' OR if it Dies during interval
            
            panel_rows.append(row)

    df_panel = pd.DataFrame(panel_rows)
    
    # Save
    panel_path = os.path.join(output_dir, "analysis_modeling_panel_with_recruits.csv")
    df_panel.to_csv(panel_path, index=False)
    print(f"Saved Modeling Panel: {panel_path} ({len(df_panel)} intervals)")
    
    return df_panel

# output_directory = os.path.dirname(file_path)
# export_analysis_files(df, df_events, output_directory)x

def apply_strict_recruitment_filter(df, gap_radius=5.0, cluster_radius=5.0):
    """
    Flags subcanopy recruits appearing near canopy gaps/thinning, then only
    counts them once the same tree_id is confirmed Alive at its next survey --
    ruling out one-off detector false positives.

    Candidates come from two tracker patterns:
      - Brand new tree IDs with no prior history ("New Arrival")
      - Existing IDs that flip Dead -> Alive ("Replacement": a sapling growing
        into an old snag's footprint gets absorbed into that ID by the
        IoU/IoMin tracker instead of spawning a new one)

    The canopy-gap check uses the *cumulative* history of Dead-labeled
    positions (forward-filled per tree through each site's survey years), not
    just trees still standing and labeled Dead in the immediately preceding
    survey -- a light gap persists after a snag itself falls and disappears
    from later surveys, and these sites are resurveyed 1-6 years apart.

    Critically, the "forest cluster" check (Point 1) requires proximity to
    trees that are *currently Alive*, not just any historical tree. This is
    what keeps the filter from flagging shrubs sitting deep inside a
    long-established, fully-dead ghost forest / marsh interior (no living
    canopy anywhere nearby) as "recruits" -- those shrubs have likely been
    there for years, not responding to recent thinning. A real recruit sits
    in an active transition zone: near a gap, AND still near living canopy.

    Returns:
        df: original dataframe with 'is_recruit' (bool) set True for every
            row of a Confirmed recruit's tree_id history.
        df_candidates: one row per candidate that passed the height/gap/
            cluster filter, tagged with recruit_status ('Confirmed' /
            'Pending' / 'Rejected') and a human-readable reason, for visual
            QA of the filter.
    """
    print("--- EXECUTING RECRUITMENT FILTER ---")
    df = df.copy()
    df = df.sort_values(['site_id', 'tree_id', 'year']).reset_index(drop=True)

    df['x'] = (df['xmin'] + df['xmax']) / 2
    df['y'] = (df['ymin'] + df['ymax']) / 2

    # Find origins of all IDs
    if 'origin_year' in df.columns:
        df = df.drop(columns=['origin_year'])
    origins = df.groupby('tree_id')['year'].min().rename('origin_year')
    df = df.merge(origins, on='tree_id', how='left')

    # Identify IoU tracking artifacts (the Dead -> Alive hijackers)
    df['prev_label'] = df.groupby('tree_id')['label'].shift(1)
    df['is_hijacker'] = (df['prev_label'] == 'Dead') & (df['label'] == 'Alive')

    # Persistence check: the tree_id's very next observation, whatever year it lands in
    df['next_label'] = df.groupby('tree_id')['label'].shift(-1)
    df['next_year'] = df.groupby('tree_id')['year'].shift(-1)

    df['is_recruit'] = False
    candidate_rows = []

    for site in df['site_id'].unique():
        site_df = df[df['site_id'] == site]
        years = sorted(site_df['year'].dropna().unique())
        if len(years) < 2:
            continue
        last_site_year = years[-1]

        # Cumulative "as of year Y" snag position, forward-filled per tree_id,
        # so a gap keeps counting even after the snag itself has fallen and
        # is no longer detected in later surveys.
        label_wide = site_df.pivot_table(index='tree_id', columns='year', values='label', aggfunc='last')
        x_wide = site_df.pivot_table(index='tree_id', columns='year', values='x', aggfunc='last')
        y_wide = site_df.pivot_table(index='tree_id', columns='year', values='y', aggfunc='last')
        label_wide = label_wide.reindex(columns=years).ffill(axis=1)
        x_wide = x_wide.reindex(columns=years).ffill(axis=1)
        y_wide = y_wide.reindex(columns=years).ffill(axis=1)

        for i in range(1, len(years)):
            prev_year = years[i - 1]
            curr_year = years[i]

            # --- THE ENVIRONMENT (Previous Year) ---
            # Point 2: Where are the gaps? (Cumulative snag history)
            dead_mask = label_wide[prev_year] == 'Dead'
            snag_coords = pd.DataFrame({
                'x': x_wide.loc[dead_mask, prev_year],
                'y': y_wide.loc[dead_mask, prev_year],
            }).dropna().values
            # Point 1: Where is the LIVING forest? Restricting to Alive trees
            # (not just any historical tree) is what excludes candidates deep
            # inside a stable, fully-dead ghost forest / marsh interior.
            prev_all_trees = site_df[(site_df['year'] == prev_year) & (site_df['label'] == 'Alive')]

            if len(snag_coords) == 0 or len(prev_all_trees) == 0:
                continue

            # --- THE CANDIDATES (Current Year) ---
            curr_df = site_df[site_df['year'] == curr_year]

            # Candidates are either brand new IDs OR established IDs that just flipped Dead->Alive
            new_id_mask = (curr_df['origin_year'] == curr_year) & (curr_df['label'] == 'Alive')
            hijacker_mask = curr_df['is_hijacker'].astype(bool)

            candidates = curr_df[new_id_mask | hijacker_mask].copy()

            if len(candidates) == 0:
                continue

            # Point 3: Must be subcanopy stature. Reuse the already-vetted
            # shrub classification (veg_class) -- raw z_elevation is a
            # normalized tidal index, NOT a height, and must not be used as
            # a height threshold here.
            candidates = candidates[candidates['veg_class'] == 'shrub']

            if len(candidates) == 0:
                continue

            # --- SPATIAL FILTERING ---
            cand_coords = candidates[['x', 'y']].values

            # Point 2: Must be near a canopy gap (Snag)
            snag_tree = cKDTree(snag_coords)
            dist_to_snag, _ = snag_tree.query(cand_coords, k=1)
            valid_gap_mask = dist_to_snag <= gap_radius

            # Point 1: Must be near currently-LIVING canopy (an active transition
            # zone), not just an isolated marsh/ghost-forest interior. A hijacker's
            # own prior-year position was Dead, so it's never in this Alive-only
            # set -- no self-match to worry about, k=1 is the true nearest living tree.
            forest_tree = cKDTree(prev_all_trees[['x', 'y']].values)
            dist_to_forest, _ = forest_tree.query(cand_coords, k=1)
            valid_cluster_mask = dist_to_forest <= cluster_radius

            # --- APPLY AND TAG ---
            # Must satisfy all conditions simultaneously
            survivors = candidates[valid_gap_mask & valid_cluster_mask].copy()

            if len(survivors) == 0:
                continue

            survivors['recruit_reason_base'] = np.where(
                survivors['is_hijacker'], 'Replacement (grew into old snag ID)', 'New Arrival'
            )
            survivors['recruit_flag_year'] = curr_year

            # --- Point 4: PERSISTENCE CHECK (rule out false positives) ---
            # Confirmed only if the same tree_id is seen Alive again at its
            # very next survey, whatever year that lands in.
            has_next = survivors['next_year'].notna()
            confirmed = has_next & (survivors['next_label'] == 'Alive')
            pending = (~has_next) & (curr_year == last_site_year)
            rejected = ~confirmed & ~pending

            survivors['recruit_status'] = np.select(
                [confirmed, pending, rejected],
                ['Confirmed', 'Pending', 'Rejected'],
                default='Rejected'
            )

            reason = survivors['recruit_reason_base'].copy()
            reason[confirmed] += (
                ' - confirmed alive at next survey ('
                + survivors.loc[confirmed, 'next_year'].astype(int).astype(str) + ')'
            )
            reason[pending] += ' - pending (flagged in final survey year)'
            reason[rejected & has_next] += ' - rejected (reverted to Dead at next survey)'
            reason[rejected & ~has_next] += ' - rejected (never seen again)'
            survivors['recruit_reason'] = reason

            candidate_rows.append(survivors)

            confirmed_ids = survivors.loc[confirmed, 'tree_id'].unique()
            if len(confirmed_ids) > 0:
                df.loc[df['tree_id'].isin(confirmed_ids), 'is_recruit'] = True

    df_candidates = pd.concat(candidate_rows, ignore_index=True) if candidate_rows else pd.DataFrame()

    if not df_candidates.empty:
        counts = df_candidates['recruit_status'].value_counts()
        print(f"Recruitment candidates: {len(df_candidates)} | "
              f"Confirmed: {counts.get('Confirmed', 0)} | "
              f"Pending: {counts.get('Pending', 0)} | "
              f"Rejected: {counts.get('Rejected', 0)}")
    else:
        print("No recruitment candidates found.")

    # Cleanup
    df = df.drop(columns=['origin_year', 'prev_label', 'is_hijacker', 'next_label', 'next_year'])

    return df, df_candidates


def calculate_gap_dynamics(df, search_radius=5.0):
    """
    Calculates spatial proximity to canopy gaps (dead trees) for all objects.
    
    Parameters:
    - df: The master dataframe containing 'xmin/xmax', 'ymin/ymax', 'year', 'site_id', and 'label'
    - search_radius: The radius (in meters) to calculate local snag density
    """
    print("--- CALCULATING CANOPY GAP DYNAMICS ---")
    
    # Initialize new feature columns
    df['dist_to_nearest_snag'] = np.nan
    df['local_snag_density'] = 0.0
    df['x'], df['y'] = (df['xmin'] + df['xmax']) / 2, (df['ymin'] + df['ymax']) / 2
    
    # Plot area for density conversion
    plot_area_ha = (np.pi * (search_radius ** 2)) / 10000.0
    
    sites = df['site_id'].unique()
    
    for site in sites:
        site_mask = df['site_id'] == site
        years = df.loc[site_mask, 'year'].unique()
        
        for year in years:
            year_mask = site_mask & (df['year'] == year)
            year_df = df[year_mask]
            
            # Isolate the gap-creators (Snags / Dead trees)
            snags_df = year_df[year_df['label'] == 'Dead']
            
            if len(snags_df) == 0:
                # No snags = no gaps. Distance is infinite, density is 0.
                df.loc[year_mask, 'dist_to_nearest_snag'] = 999.0 
                continue

            
                
            snag_coords = snags_df[['x', 'y']].values
            all_coords = year_df[['x', 'y']].values
            
            # Build the spatial index of the light gaps
            snag_tree = cKDTree(snag_coords)
            
            # 1. Distance to Nearest Snag
            # query() returns the distance to the nearest neighbor in the snag_tree
            distances, _ = snag_tree.query(all_coords, k=1)
            df.loc[year_mask, 'dist_to_nearest_snag'] = distances
            
            # 2. Local Snag Density (Gap Intensity)
            # query_ball_point() returns all snags within the search_radius
            neighbors = snag_tree.query_ball_point(all_coords, r=search_radius)
            snag_counts = np.array([len(n) for n in neighbors])
            
            # Convert raw count to Snags/Hectare
            df.loc[year_mask, 'local_snag_density'] = snag_counts / plot_area_ha
            
    print(f"Gap dynamics calculated. (Search Radius: {search_radius}m)")
    print("Features 'dist_to_nearest_snag' and 'local_snag_density' appended.\n")
    return df


if __name__ == "__main__":
    pass