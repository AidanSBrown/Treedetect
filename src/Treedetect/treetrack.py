import glob
import os
import re

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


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


# ---------------------------------------------------------------------------------------------------------
# Markov community model: composition and raw transition rates per elevation band
# ---------------------------------------------------------------------------------------------------------

def _band_edges(band_width, z_max):
    edges = np.arange(0, z_max + band_width, band_width)
    return edges, np.round((edges[:-1] + edges[1:]) / 2, 3)


def community_table(comb, panel, sites=None, band_width=0.25, z_max=3.5, shrub_height=10.0,
                    min_stems=20, min_exposure=100.0, perband_fall=None, fall_min_exposure=40.0,
                    salinity=None, pooled=True):
    """
    Composition and raw annual transition rates for each site and elevation (Z*) band: the community table
    behind the Markov model of forest-to-marsh transition.

    States per stem: **Canopy** or **Shrub** while alive, **Snag** when standing dead, then **Fallen**
    (absorbing). Canopy vs shrub is a fixed identity per stem, set once from its earliest valid height
    (< ``shrub_height`` m is a shrub), so a crown that loses height as it dies keeps its class.

    Per site and band:
      - composition ``f_canopy``, ``f_shrub``, ``f_snag`` among the stems standing in the site's latest flight
        (bands with fewer than ``min_stems`` stems are left out);
      - mortality ``m_hazard`` = Alive->Dead events per tree-year of exposure (raw, exposure-weighted), shown
        only where the band has at least ``min_exposure`` tree-years (else NaN, composition kept);
      - fall ``fall_hazard`` = fall events per snag-year over Dead-start intervals of 2+ years (the stringent
        replacement-evidence rule of ``build_survival_panel``): per band where the site is in
        ``perband_fall`` and the band has ``fall_min_exposure`` snag-years, otherwise the site's flat rate;
      - ``mort_prob_annual`` and ``fall_prob_annual`` = 1 - exp(-hazard).

    Args:
        comb: the long table from ``build_combined_transitions`` (site_id, tree_id, year, label,
            canopy_height, veg_class, z_elevation).
        panel: the interval table from ``build_survival_panel``.
        sites: sites in output order (default: sorted site ids).
        band_width, z_max: Z* bands of ``band_width`` from 0 to ``z_max``.
        shrub_height: height (m) below which a stem is a shrub.
        min_stems: minimum standing stems for a band to be reported.
        min_exposure: minimum tree-years for a band's own mortality rate.
        perband_fall: sites (and "ALL") whose fall rate is resolved per band; default: every site.
        fall_min_exposure: minimum snag-years for a per-band fall rate.
        salinity: optional ``{site: value}`` written to a ``salinity`` column (the pooled row gets the mean).
        pooled: also report every band pooled across sites as site "ALL".

    Returns:
        DataFrame, one row per (site, band): site_id, [salinity], z_mid, z_lo, z_hi, n_stems, f_canopy,
        f_shrub, f_snag, f_alive, m_hazard, mort_prob_annual, raw_m_exp, fall_hazard, fall_prob_annual,
        fall_basis, raw_fall_hazard, raw_fall_exp. Add recruitment with ``canopy_opening_recruitment`` and
        turn the table into annual probabilities with ``transition_matrix``.
    """
    edges, mids = _band_edges(band_width, z_max)
    sites = list(sites) if sites is not None else sorted(comb['site_id'].dropna().unique())
    keys = sites + (['ALL'] if pooled else [])
    perband_fall = set(keys) if perband_fall is None else set(perband_fall)

    trans = comb.copy()
    trans['label'] = trans['label'].astype(str).str.strip().str.title()
    trans = trans[(trans['canopy_height'] >= 0) & (trans['canopy_height'] <= 50)]
    trans = trans[trans['veg_class'].isin(['tree', 'shrub'])]
    first_height = trans[trans.canopy_height > 0.5].sort_values('year').groupby('tree_id').canopy_height.first()
    trans['fixed'] = trans.tree_id.map(first_height.lt(shrub_height).map({True: 'shrub', False: 'tree'}))
    trans = trans.dropna(subset=['fixed'])
    trans['state'] = np.where(trans.label == 'Dead', 'Snag', np.where(trans.fixed == 'shrub', 'Shrub', 'Canopy'))
    trans['zb'] = pd.cut(trans['z_elevation'], bins=edges, labels=mids)

    pz = panel.copy()
    pz['zb'] = pd.cut(pz['z_elevation'], bins=edges, labels=mids).astype(float)
    pz['dt'] = pz.interval_length.clip(lower=1)
    alive = pz[pz.start_state == 'Alive']
    dead = pz[(pz.start_state == 'Dead') & (pz.interval_length >= 2)]

    def per_band(df, event):
        out = {}
        for key in keys:
            sub = df if key == 'ALL' else df[df.site_id == key]
            for zb, r in sub.groupby('zb', observed=True).agg(e=(event, 'sum'), x=('dt', 'sum')).iterrows():
                out[(key, float(zb))] = (r.e / r.x if r.x > 0 else np.nan, r.x)
        return out

    def flat(df, event):
        out = {key: (df[df.site_id == key][event].sum() / df[df.site_id == key].dt.sum()
                     if df[df.site_id == key].dt.sum() else np.nan) for key in sites}
        out['ALL'] = df[event].sum() / df.dt.sum()
        return out

    raw_m, raw_f, flat_f = per_band(alive, 'mortality_event'), per_band(dead, 'fall_event'), flat(dead, 'fall_event')
    mean_sal = float(np.mean(list(salinity.values()))) if salinity else np.nan

    rows = []
    for key in keys:
        tg = trans if key == 'ALL' else trans[trans.site_id == key]
        latest = (tg.loc[tg.groupby('site_id')['year'].transform('max') == tg['year']] if key == 'ALL'
                  else tg[tg.year == tg.year.max()])
        for zb in mids:
            band = latest[latest.zb == zb]
            if len(band) < min_stems:
                continue
            f = {s: float((band.state == s).mean()) for s in ['Canopy', 'Shrub', 'Snag']}
            rm, rm_exp = raw_m.get((key, float(zb)), (np.nan, 0.0))
            m = rm if (not pd.isna(rm) and rm_exp >= min_exposure) else np.nan
            rf, rf_exp = raw_f.get((key, float(zb)), (np.nan, 0.0))
            if key in perband_fall and rf_exp >= fall_min_exposure and not pd.isna(rf):
                phi, basis = rf, 'per-band'
            else:
                phi, basis = flat_f[key], 'site-flat'
            row = {'site_id': key}
            if salinity is not None:
                row['salinity'] = mean_sal if key == 'ALL' else salinity.get(key, np.nan)
            row.update({'z_mid': float(zb), 'z_lo': round(float(zb) - band_width / 2, 3),
                        'z_hi': round(float(zb) + band_width / 2, 3), 'n_stems': len(band),
                        'f_canopy': f['Canopy'], 'f_shrub': f['Shrub'], 'f_snag': f['Snag'],
                        'f_alive': f['Canopy'] + f['Shrub'],
                        'm_hazard': m, 'mort_prob_annual': np.nan if pd.isna(m) else 1 - np.exp(-m), 'raw_m_exp': rm_exp,
                        'fall_hazard': phi, 'fall_prob_annual': np.nan if pd.isna(phi) else 1 - np.exp(-phi),
                        'fall_basis': basis, 'raw_fall_hazard': rf, 'raw_fall_exp': rf_exp})
            rows.append(row)
    return pd.DataFrame(rows)


def canopy_opening_recruitment(table, smooth=3):
    """
    Add shrub recruitment to a ``community_table`` (optional; the rate used by Brown et al.'s Markov model).

    Recruitment into Shrub is treated as an external source paced by canopy opening across the elevation
    gradient: ``recruit_rate`` = rho = max(0, v * dC/dZ*), where C is the canopy share (``f_canopy``, lightly
    smoothed over ``smooth`` bands) and v, one value per site, is fitted by least squares through the origin
    from v * C' = m * C over bands where the canopy share rises with Z* and mortality is defined. It is zero
    where there is no canopy to open (the marsh front) and where the canopy is closed (the interior). Space
    is read as time (a space-for-time assumption), and drones cannot see the understory, so treat it as a
    lower bound.

    Also adds ``recruit_maint`` = m * f_shrub (the shrub die-off flux, a maintenance baseline) and
    ``sft_velocity`` (v). Returns a copy.
    """
    out = table.copy()
    out['recruit_rate'] = np.nan
    out['recruit_maint'] = out['m_hazard'] * out['f_shrub']
    out['sft_velocity'] = np.nan
    for _site, group in out.groupby('site_id'):
        d = group.sort_values('z_mid')
        z, m = d.z_mid.values, d.m_hazard.values
        cs = pd.Series(d.f_canopy.values).rolling(smooth, center=True, min_periods=1).mean().values
        dcdz = np.gradient(cs, z)
        ok = (dcdz > 1e-3) & np.isfinite(m)
        v = float(np.sum(m[ok] * cs[ok] * dcdz[ok]) / np.sum(dcdz[ok] ** 2)) if ok.sum() >= 2 else 0.0
        out.loc[d.index, 'recruit_rate'] = np.clip(v * dcdz, 0, None)
        out.loc[d.index, 'sft_velocity'] = v
    return out


def transition_matrix(table):
    """
    Annual transition probabilities from a ``community_table``, in tidy form (one row per edge).

    States Canopy, Shrub, Snag and Fallen (absorbing). Canopy->Snag and Shrub->Snag share the band's community
    mortality; Snag->Fallen is the fall probability. If the table has ``recruit_rate`` (from
    ``canopy_opening_recruitment``), an External->Shrub row with ``kind="source"`` carries it: an input of new
    shrubs, not a row-stochastic transition. Bands without a mortality rate are skipped.

    Returns:
        DataFrame: site_id, z_mid, from_state, to_state, annual_prob, kind.
    """
    rows = []
    has_recruitment = 'recruit_rate' in table.columns
    for _, r in table.iterrows():
        if pd.isna(r['mort_prob_annual']):
            continue
        pm, pf = r['mort_prob_annual'], r['fall_prob_annual']
        edges = [('Canopy', 'Snag', pm, 'markov'), ('Canopy', 'Canopy', 1 - pm, 'markov'),
                 ('Shrub', 'Snag', pm, 'markov'), ('Shrub', 'Shrub', 1 - pm, 'markov'),
                 ('Snag', 'Fallen', pf, 'markov'), ('Snag', 'Snag', 1 - pf, 'markov'),
                 ('Fallen', 'Fallen', 1.0, 'markov')]
        if has_recruitment:
            edges.append(('External', 'Shrub', r['recruit_rate'], 'source'))
        for frm, to, val, kind in edges:
            rows.append({'site_id': r['site_id'], 'z_mid': r['z_mid'], 'from_state': frm, 'to_state': to,
                         'annual_prob': float(val), 'kind': kind})
    return pd.DataFrame(rows)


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
