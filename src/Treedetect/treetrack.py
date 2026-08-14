import pandas as pd
import numpy as np
import geopandas as gpd
import os
import re
from shapely.geometry import Point
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import KDTree
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from concurrent.futures import ProcessPoolExecutor, as_completed

# box geometry helpers -- single source of truth in geometry.py
from .geometry import compute_iou, compute_iomin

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

def track_trees(site_prefix, yearly_files, iou_threshold=0.3):
    """
    Robust Tracker with Rolling Average Anchor.
    - Uses IoMin to catch size differences.
    - Updates Anchor with every match to stabilize against drift/outliers.
    """
    if not yearly_files: return pd.DataFrame()

    sorted_years = sorted(yearly_files.keys())
    print(f"--- Tracking Site: {site_prefix} ---")

    # 1. Initialize
    first_year = sorted_years[0]
    first_df = pd.read_csv(yearly_files[first_year])
    
    master_tree_list = []
    for i, row in first_df.iterrows():
        tree_id = f"{site_prefix}_{i}"
        
        # Init Anchor
        anchor_box = [row['xmin'], row['ymin'], row['xmax'], row['ymax']]
        anchor_label = str(row['label']).lower()
        
        tree_record = {
            'tree_id': tree_id, 
            'site_id': site_prefix,
            'anchor_box': anchor_box,
            'anchor_label': anchor_label,
            'n_obs': 1  # Track how many years have contributed to this anchor
        }
        for col, val in row.items(): tree_record[f"{col}_{first_year}"] = val
        master_tree_list.append(tree_record)

    # 2. Iterate Years
    for year in sorted_years[1:]:
        current_df = pd.read_csv(yearly_files[year])
        possible_matches = []

        for master_idx, master_tree in enumerate(master_tree_list):
            mbox = master_tree['anchor_box']
            mlabel = master_tree['anchor_label']
            
            for new_idx, new_row in current_df.iterrows():
                nbox = [new_row['xmin'], new_row['ymin'], new_row['xmax'], new_row['ymax']]
                nlabel = str(new_row['label']).lower()
                
                iou = compute_iou(mbox, nbox)
                iomin = compute_iomin(mbox, nbox)
                
                score = -1
                
                # A. Standard Overlap
                if iou > iou_threshold: 
                    score = iou + 1.0
                
                # B. Containment Match (Big Anchor <-> Small Box)
                # Catches Mortality (Alive->Dead) AND bad initial crops (Small->Big)
                elif iomin > 0.5:
                    # If biological reason (Alive->Dead), boost score slightly
                    if 'dead' in nlabel and 'alive' in mlabel:
                         score = 0.6 + (iomin * 0.1)
                    # If just size mismatch (Small 2019 -> Big 2020), allow it
                    else:
                         score = 0.5 + (iomin * 0.1)

                if score > 0:
                    possible_matches.append((score, master_idx, new_idx))

        # 3. Resolve Matches
        possible_matches.sort(key=lambda x: x[0], reverse=True)
        matched_master = set()
        matched_new = set()

        for score, m_idx, n_idx in possible_matches:
            if m_idx not in matched_master and n_idx not in matched_new:
                # Update Data Columns
                new_data = current_df.iloc[n_idx]
                for col, val in new_data.items():
                    master_tree_list[m_idx][f"{col}_{year}"] = val
                
                # --- UPDATE ANCHOR (The Fix) ---
                # We blend the new box into the anchor to stabilize it.
                current_anchor = master_tree_list[m_idx]['anchor_box']
                new_box = [new_data['xmin'], new_data['ymin'], new_data['xmax'], new_data['ymax']]
                n_obs = master_tree_list[m_idx]['n_obs']
                
                new_anchor = update_anchor(current_anchor, new_box, n_obs)
                
                master_tree_list[m_idx]['anchor_box'] = new_anchor
                master_tree_list[m_idx]['n_obs'] += 1
                
                # Update label preference?
                # If it was Alive and is now Dead, keep 'Alive' as anchor label?
                # Actually, keeping the *history* of labels is handled in columns.
                # For 'anchor_label', we might want to keep the 'Alive' state if seen, 
                # as it implies the "True Size" of the tree.
                if 'alive' in str(new_data['label']).lower():
                    master_tree_list[m_idx]['anchor_label'] = 'alive'
                
                matched_master.add(m_idx)
                matched_new.add(n_idx)

        # 4. New Recruits
        unmatched_new = current_df[~current_df.index.isin(matched_new)]
        for i, row in unmatched_new.iterrows():
            new_id = f"{site_prefix}_{len(master_tree_list)}"
            anchor_box = [row['xmin'], row['ymin'], row['xmax'], row['ymax']]
            
            tree_record = {
                'tree_id': new_id, 'site_id': site_prefix,
                'anchor_box': anchor_box, 
                'anchor_label': str(row['label']).lower(),
                'n_obs': 1
            }
            for col, val in row.items(): tree_record[f"{col}_{year}"] = val
            master_tree_list.append(tree_record)

    # Clean up
    final_list = [{k:v for k,v in r.items() if not k.startswith('anchor') and k != 'n_obs'} for r in master_tree_list]
    return pd.DataFrame(final_list)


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
    years = sorted(list(set(
        [int(m.group(1)) for col in df.columns if (m := year_pattern.search(col))]
    )))
    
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
        
        # Rename columns: remove suffix (e.g., 'label_2019' -> 'label')
        rename_map = {col: col.replace(suffix, '') for col in year_cols}
        subset = subset.rename(columns=rename_map)
        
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
# export_analysis_files(df, df_events, output_directory)


# ---------------------------------------------------------
# 3. Analysis
# ---------------------------------------------------------

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import statsmodels.formula.api as smf
# import statsmodels.api as sm

# # --- CONFIGURATION ---
# INPUT_FILE = '~/Desktop/Geospatial/Clean_Data/salinity_work/analysis_modeling_panel.csv'
# OUTPUT_DIR = '~/Desktop/Geospatial/Clean_Data/salinity_work/plots/'

# # Ensure output directory exists
# import os
# if not os.path.exists(OUTPUT_DIR):
#     os.makedirs(OUTPUT_DIR)

# def load_and_prep(path):
#     print(f"Loading {path}...")
#     df = pd.read_csv(path)
    
#     # 1. Standardize Covariates (Z-scores) 
#     # Critical for comparing effect sizes between Elevation (meters) and Salinity (ppt)
#     df['z_elev_scaled'] = (df['z_elevation'] - df['z_elevation'].mean()) / df['z_elevation'].std()
    
#     # Handle missing salinity if necessary
#     if 'salinity' in df.columns:
#         df['sal_scaled'] = (df['salinity'] - df['salinity'].mean()) / df['salinity'].std()
    
#     print(f"Data Loaded: {len(df)} intervals.")
#     return df

# def run_logistic_model(data, formula, model_name):
#     print(f"\n--- RUNNING MODEL: {model_name} ---")
#     print(f"Formula: {formula}")
#     print(f"N = {len(data)}")
    
#     # Using GEE (Generalized Estimating Equations) to account for 
#     # repeated measures on the same tree or site (Cluster Robust Errors)
#     # If site_id is your cluster:
#     model = smf.gee(formula, groups=data['site_id'], data=data, family=sm.families.Binomial()) # using multiple sites-- add groups=data['site_id'] if needed
#     result = model.fit()
    
#     print(result.summary())
    
#     # Extract Odds Ratios
#     params = result.params
#     conf = result.conf_int()
#     conf['OR'] = params
#     conf.columns = ['2.5%', '97.5%', 'OR']
#     print("\nOdds Ratios (Exp(Coef)):")
#     print(np.exp(conf))

#     return result

# def plot_probability_curve(model, data, x_var, y_var, x_label, title):
#     """
#     Plots the Model Curve (Predicted Probability) vs Empirical Data (Binned)
#     """
#     plt.figure(figsize=(8, 6))
    
#     # 1. Plot Empirical Bins (The "Truth")
#     # Bin the x_variable into 10 deciles and calculate mean probability
#     data['bin'] = pd.qcut(data[x_var], q=10, duplicates='drop')
#     binned = data.groupby('bin', observed=True).agg({
#         x_var: 'mean',
#         y_var: 'mean',
#         'tree_id': 'count'
#     }).reset_index()
    
#     # FIX: Removed 'label' argument to prevent TypeError
#     sns.scatterplot(
#         data=binned, x=x_var, y=y_var, 
#         size='tree_id', sizes=(50, 400), color='black', alpha=0.7
#     )
    
#     # 2. Plot Model Prediction (The "Fit")
#     x_range = np.linspace(data[x_var].min(), data[x_var].max(), 100)
#     pred_data = pd.DataFrame({x_var: x_range})
    
#     # Fill other model covariates with their mean
#     for col in model.model.exog_names:
#         if col not in [x_var, 'Intercept']:
#             pred_data[col] = data[col].mean()
            
#     pred_probs = model.predict(pred_data)
    
#     plt.plot(x_range, pred_probs, color='red', linewidth=3, label='Model Fit')

#     # 3. Manual Legend Entry (The Workaround)
#     # We add an invisible dot to the legend to replace the one we removed from scatterplot
#     plt.plot([], [], 'o', color='black', alpha=0.7, label='Observed (Binned)')
    
#     # Formatting
#     plt.xlabel(x_label)
#     plt.ylabel(f"Probability of {title}")
#     plt.title(f"{title} vs {x_label}")
#     plt.grid(True, linestyle='--', alpha=0.5)
#     plt.legend()
#     plt.ylim(-0.05, 1.05)
    
#     save_path = os.path.join(OUTPUT_DIR, f"plot_{title}_{x_var}.png")
#     plt.savefig(save_path, dpi=300)
#     print(f"Saved Plot: {save_path}")
#     plt.close()

# # # --- MAIN EXECUTION ---
# df = load_and_prep(INPUT_FILE)

# # 1. MORTALITY MODEL
# # Subset: Only trees that were ALIVE at the start of the interval
# mortality_data = df[df['start_state'] == 'Alive'].copy()

# # Note: We weight by interval_length? 
# # Or just accept that a 6-year gap has higher risk than 1-year.
# # For simple logistic, we model the binary outcome. 
# # (Advanced: Use Complementary Log-Log link for variable time intervals, but Logit is robust for now)

# mort_model = run_logistic_model(
#     mortality_data, 
#     formula='mortality_event ~ z_elevation + salinity + marsh_dist', 
#     model_name='Mortality Risk'
# )

# plot_probability_curve(mort_model, mortality_data, 'z_elevation', 'mortality_event', 'Elevation (NAVD88 m)', 'Mortality')
# if 'salinity' in mortality_data.columns:
#     plot_probability_curve(mort_model, mortality_data, 'salinity', 'mortality_event', 'Salinity (ppt)', 'Mortality')


# # 2. SNAG FALL MODEL (Persistence)
# # Subset: Only trees that were DEAD at the start of the interval
# # (We want to know: Given it's a snag, what makes it fall?)
# fall_data = df[df['start_state'] == 'Dead'].copy()

# if len(fall_data) > 50:
#     fall_model = run_logistic_model(
#         fall_data,
#         formula='fall_event ~ z_elevation + salinity + marsh_dist',
#         model_name='Snag Fall Risk'
#     )
    
#     plot_probability_curve(fall_model, fall_data, 'z_elevation', 'fall_event', 'Elevation (NAVD88 m)', 'Snag Fall')
# else:
#     print("Not enough standing dead trees to model Fall Risk rigorously.")






# #--------------------------------------------------------------
# # MEAN SITE SALINITY MODELS
# #--------------------------------------------------------------
# import statsmodels.api as sm
# from scipy import stats

# import pandas as pd

# # 1. Load the structured modeling panel (NOT the raw tracking data)
# INPUT_FILE = '~/Desktop/Geospatial/Clean_Data/salinity_work/analysis_modeling_panel.csv'
# df = pd.read_csv(INPUT_FILE)

# # 2. Calculate Mean Site Salinity and merge it into the dataframe
# if 'salinity' in df.columns:
#     site_salinity = df.groupby('site_id')['salinity'].mean().reset_index()
#     site_salinity.columns = ['site_id', 'mean_site_salinity']
#     df = df.merge(site_salinity, on='site_id', how='left')
# else:
#     raise ValueError("CRITICAL ERROR: 'salinity' column is missing from the modeling panel.")

# def run_site_specific_models(data, target_col, title, target_z=1):
#     print("\n" + "="*60)
#     print(f"SITE-BY-SITE MODELS: {title}")
#     print("="*60)
    
#     results_list = []
#     sites = data['site_id'].unique()
    
#     for site in sites:
#         site_data = data[data['site_id'] == site].copy()
        
#         if len(site_data[target_col].unique()) < 2:
#             print(f"[{site.upper()}] SKIPPED: No variance in outcome.")
#             continue
            
#         X = site_data[['z_elevation']]
#         X = sm.add_constant(X)
#         y = site_data[target_col]
        
#         try:
#             model = sm.Logit(y, X).fit(disp=0)
            
#             coef = model.params['z_elevation']
#             pval = model.pvalues['z_elevation']
#             intercept = model.params['const']
            
#             # --- THE NEW MATH ---
#             # Calculate Log-Odds at specific Z elevation: y = mx + b
#             log_odds_at_z = intercept + (coef * target_z)
            
#             results_list.append({
#                 'Site': site.upper(),
#                 'N_Obs': len(site_data),
#                 'Events': site_data[target_col].sum(),
#                 'Intercept': intercept,
#                 'Elev_Coef': coef,
#                 'Elev_P_Value': pval,
#                 f'LogOdds_Z{target_z}': log_odds_at_z, # Store the specific risk
#                 'Mean_Salinity': site_data['mean_site_salinity'].iloc[0] if 'mean_site_salinity' in site_data.columns else np.nan
#             })
            
#         except np.linalg.LinAlgError:
#             print(f"[{site.upper()}] SKIPPED: Matrix inversion failed.")
            
#     if results_list:
#         res_df = pd.DataFrame(results_list)
#         res_df = res_df.sort_values(by='Mean_Salinity')
        
#         print("\nSUMMARY TABLE:")
#         pd.options.display.float_format = '{:.3f}'.format
#         print(res_df.to_string(index=False))
#         return res_df
#     else:
#         print("No valid site models could be generated.")
#         return None


# def analyze_and_plot_meta_effects(mort_results_df, fall_results_df, output_dir, target_z=1.5):
#     print("\n" + "="*60)
#     print(f"META-ANALYSIS: SITE SALINITY EFFECTS AT Z={target_z}")
#     print("="*60)
    
#     import os
#     if not os.path.exists(output_dir):
#         os.makedirs(output_dir)

#     plt.figure(figsize=(8, 6))
    
#     # Use the new Log-Odds column for the Y-axis
#     y_col = f'LogOdds_Z{target_z}'
    
#     sns.regplot(
#         data=mort_results_df, 
#         x='Mean_Salinity', 
#         y=y_col,
#         scatter_kws={'s': 150, 'color': 'darkred', 'edgecolor': 'black'},
#         line_kws={'color': 'black', 'linestyle': '--'}
#     )
    
#     for i, row in mort_results_df.iterrows():
#         plt.text(row['Mean_Salinity'] + 0.1, row[y_col], row['Site'], 
#                  fontsize=12, fontweight='bold')

#     # Calculate correlation based on the shifted risk
#     r, p = stats.pearsonr(mort_results_df['Mean_Salinity'], mort_results_df[y_col])
    
#     plt.title(f"Mortality Risk at Z={target_z}m vs Mean Site Salinity\n(r = {r:.2f}, p = {p:.3f})", fontsize=14)
#     plt.xlabel("Mean Site Salinity (ppt)", fontsize=12)
#     plt.ylabel(f"Mortality (Log-Odds at Z={target_z}m)", fontsize=12)
#     plt.grid(True, linestyle=':', alpha=0.6)
    
#     save_path = os.path.join(output_dir, f"meta_MeanSalinity_vs_Mortality_Z{target_z}.png")
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     print(f"Saved Meta-Plot: {save_path}")
#     plt.close()

#     print("\nSnag Persistence (Ghost Forest Density) by Mean Salinity:")
#     print(fall_results_df[['Site', 'Mean_Salinity', 'N_Obs']].sort_values('Mean_Salinity').to_string(index=False))

# # --- EXECUTE THE META-ANALYSIS ---
# # Run the models (the target_z=1.5 is already set as default in the function definition)
# mortality_data = df[df['start_state'] == 'Alive'].copy()
# mort_results = run_site_specific_models(mortality_data, 'mortality_event', 'MORTALITY RISK')

# fall_data = df[df['start_state'] == 'Dead'].copy()
# if len(fall_data) > 50:
#     fall_results = run_site_specific_models(fall_data, 'fall_event', 'SNAG FALL RISK')

# OUTPUT_DIR = '~/Desktop/Geospatial/Clean_Data/salinity_work/plots/'

# if mort_results is not None and fall_results is not None:
#     analyze_and_plot_meta_effects(mort_results, fall_results, OUTPUT_DIR)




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
            hijacker_mask = curr_df['is_hijacker'] == True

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

    if candidate_rows:
        df_candidates = pd.concat(candidate_rows, ignore_index=True)
    else:
        df_candidates = pd.DataFrame()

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


    # # ---------------------------------------------------------
    # # MAIN EXECUTION
    # # ---------------------------------------------------------
    # file_path = '~/Desktop/Geospatial/Clean_Data/salinity_work/combined_transitions_data.csv'
    # output_path = '~/Desktop/Geospatial/Clean_Data/salinity_work/combined_transitions_with_recruits.csv'
    # output_dir = os.path.dirname(file_path)

    # df = pd.read_csv(file_path)

    # df['x_center'] = (df['xmin'] + df['xmax']) / 2
    # df['y_center'] = (df['ymin'] + df['ymax']) / 2
    # # Standardize
    # df['label'] = df['label'].str.strip().str.title()
    # df = df.sort_values(by=['site_id', 'tree_id', 'year'])

    # # 1. GAP DYNAMICS (per-observation snag proximity/density covariates)
    # df = calculate_gap_dynamics(df, search_radius=5.0)

    # # 2. RECRUITMENT DETECTION (candidate ID + height/gap/cluster filter + persistence confirmation)
    # df, df_recruit_candidates = apply_strict_recruitment_filter(df, gap_radius=5.0, cluster_radius=5.0)

    # # Map Site -> All Survey Years
    # site_survey_years = df.groupby('site_id')['year'].unique().apply(sorted).to_dict()

    # # 3. PRE-COMPUTE SPATIAL INDEX FOR DEAD TREES
    # # ---------------------------------------------------------
    # # We need to quickly query: "Is there a dead tree at (x,y) in Site S, Year Y?"
    # print("Building spatial indexes for fall verification...")
    # dead_lookup = {}
    # # Filter only Dead trees
    # dead_trees = df[df['label'] == 'Dead']

    # if not dead_trees.empty:
    #     for (site, year), group in dead_trees.groupby(['site_id', 'year']):
    #         # Drop NaNs just in case
    #         coords = group[['x_center', 'y_center']].dropna().values
    #         if len(coords) > 0:
    #             tree_idx = KDTree(coords)
    #             dead_lookup[(site, year)] = tree_idx

    # print(f"Loaded {len(df)} records. Analyzing transitions...")

    # # 4. STATE RATCHET LOGIC (With Strict Fall Check)
    # # ---------------------------------------------------------
    # events = []

    # for (site, tree), history in df.groupby(['site_id', 'tree_id']):

    #     obs_years = history['year'].values
    #     obs_labels = history['label'].values

    #     # --- A. OBSERVED TRANSITIONS ---
    #     for i in range(len(obs_years) - 1):
    #         year_a = obs_years[i]
    #         label_a = obs_labels[i]

    #         year_b = obs_years[i+1]
    #         label_b = obs_labels[i+1]

    #         gap = year_b - year_a

    #         # 1. MORTALITY (Alive -> Dead)
    #         if label_a == 'Alive' and label_b == 'Dead':
    #             events.append({
    #                 'tree_id': tree, 'site_id': site, 'event_type': 'Mortality',
    #                 'reason': 'Observed (Alive->Dead)', 'event_year': year_b, 'gap_years': gap,
    #                 'x': history.iloc[i]['x_center'], 'y': history.iloc[i]['y_center'],
    #                 'z_elevation': history.iloc[i]['z_elevation']
    #             })

    #         # 2. REPLACEMENT (Dead -> Alive)
    #         elif label_a == 'Dead' and label_b == 'Alive':
    #             if gap == 1:
    #                 # SHORT GAP: Detection Error (Alive -> Error -> Alive). Ignore.
    #                 pass
    #             else:
    #                 # LONG GAP (>1 Year): Replacement of fallen tree with shrub.
    #                 events.append({
    #                     'tree_id': tree, 'site_id': site, 'event_type': 'Fall',
    #                     'reason': 'Replacement (Dead->Alive)', 'event_year': year_b, 'gap_years': gap,
    #                     'x': history.iloc[i]['x_center'], 'y': history.iloc[i]['y_center'],
    #                     'z_elevation': history.iloc[i]['z_elevation']
    #                 })

    #     # --- B. TERMINAL DISAPPEARANCE (Strict Fall Check) ---
    #     last_year = obs_years[-1]
    #     last_label = obs_labels[-1]

    #     all_site_years = np.array(site_survey_years[site])
    #     future_surveys = all_site_years[all_site_years > last_year]

    #     if len(future_surveys) > 0:
    #         disappear_year = future_surveys[0]
    #         gap = disappear_year - last_year

    #         # 3. FALL CHECK (Dead -> Gone)
    #         if last_label == 'Dead':
    #             # --- STRICT CHECK: Is there a Dead tree nearby in the disappear_year? ---
    #             is_false_fall = False

    #             # Get last known location
    #             last_x = history.iloc[-1]['x_center']
    #             last_y = history.iloc[-1]['y_center']

    #             if not np.isnan(last_x) and not np.isnan(last_y):
    #                 # Look up spatial index for this site + year
    #                 if (site, disappear_year) in dead_lookup:
    #                     spatial_index = dead_lookup[(site, disappear_year)]
    #                     # Query for nearest neighbor within 3 meters
    #                     dists, _ = spatial_index.query([last_x, last_y], k=1, distance_upper_bound=3.0)

    #                     if dists != float('inf'):
    #                         # Found a dead tree within 3m! This is likely an ID switch.
    #                         is_false_fall = True

    #             if is_false_fall:
    #                 # Log as "False Fall" for audit, but NOT as a real Fall event
    #                 events.append({
    #                     'tree_id': tree, 'site_id': site, 'event_type': 'False Fall',
    #                     'reason': 'Neighbor Found (ID Switch)', 'event_year': disappear_year, 'gap_years': gap,
    #                     'x': last_x, 'y': last_y, 'z_elevation': history.iloc[-1]['z_elevation']
    #                 })
    #             else:
    #                 # Confirmed Fall
    #                 events.append({
    #                     'tree_id': tree, 'site_id': site, 'event_type': 'Fall',
    #                     'reason': 'Gone (Dead->Missing)', 'event_year': disappear_year, 'gap_years': gap,
    #                     'x': last_x, 'y': last_y, 'z_elevation': history.iloc[-1]['z_elevation']
    #                 })

    # # 5. ADD CONFIRMED RECRUITMENT EVENTS TO THE SAME EVENTS LIST
    # # ---------------------------------------------------------
    # if not df_recruit_candidates.empty:
    #     confirmed_recruits = df_recruit_candidates[df_recruit_candidates['recruit_status'] == 'Confirmed']
    #     for _, row in confirmed_recruits.iterrows():
    #         events.append({
    #             'tree_id': row['tree_id'], 'site_id': row['site_id'], 'event_type': 'Recruitment',
    #             'reason': row['recruit_reason_base'], 'event_year': row['recruit_flag_year'],
    #             'gap_years': row['next_year'] - row['recruit_flag_year'],
    #             'x': row['x'], 'y': row['y'], 'z_elevation': row['z_elevation']
    #         })

    # # ---------------------------------------------------------
    # # 6. EXPORT
    # # ---------------------------------------------------------
    # df_events = pd.DataFrame(events)

    # if not df_events.empty:
    #     print("\n--- EVENTS CAPTURED ---")
    #     print(df_events['event_type'].value_counts())

    #     def export_gdf(data, filename):
    #         if data.empty: return
    #         data = data.dropna(subset=['x', 'y'])

    #         geometry = [Point(xy) for xy in zip(data['x'], data['y'])]
    #         gdf = gpd.GeoDataFrame(data, geometry=geometry, crs="EPSG:26918")

    #         out_path = os.path.join(output_dir, f"{filename}.gpkg")

    #         gdf.to_file(out_path, driver="GPKG")
    #         print(f"Saved: {out_path} ({len(gdf)} features)")

    #     export_gdf(df_events[df_events['event_type'] == 'Mortality'], "mortality_events_strict")
    #     export_gdf(df_events[df_events['event_type'] == 'Fall'], "fall_events_strict")
    #     # Export False Falls to check if the logic is working
    #     export_gdf(df_events[df_events['event_type'] == 'False Fall'], "false_falls_audit")
    #     # Confirmed recruits only -- feeds the recruitment-by-elevation numbers
    #     export_gdf(df_events[df_events['event_type'] == 'Recruitment'], "recruitment_events_confirmed")

    #     # Full candidate audit (Confirmed + Pending + Rejected) so the spatial
    #     # filter can be sanity-checked visually, same pattern as false_falls_audit
    #     if not df_recruit_candidates.empty:
    #         audit_cols = ['tree_id', 'site_id', 'recruit_status', 'recruit_reason', 'recruit_flag_year',
    #                     'next_year', 'x', 'y', 'z_elevation', 'canopy_height', 'veg_class']
    #         export_gdf(df_recruit_candidates[audit_cols].copy(), "recruitment_candidates_audit")
    # else:
    #     print("No events found.")

    # # 7. MODELING PANEL (events list + per-interval covariates, incl. is_recruit)
    # # ---------------------------------------------------------
    # export_analysis_files(df, df_events, output_dir)

    # # 8. SAVE ENRICHED TRACKING DATA
    # # ---------------------------------------------------------
    # df.to_csv(output_path, index=False)
    # print(f"Saved enriched tracking data: {output_path}")


if __name__ == "__main__":
    
    # files_list = ["~/Desktop/Geospatial/2026_data/di_2026_final.csv", 
    #               "~/Desktop/Geospatial/2026_data/gi_2026_final.csv", 
    #               "~/Desktop/Geospatial/2026_data/mb_2026_final.csv", 
    #               "~/Desktop/Geospatial/2026_data/mn_2026_final.csv", 
    #               "~/Desktop/Geospatial/2026_data/ms_2026_final.csv", 
    #               "~/Desktop/Geospatial/2026_data/pc_2026_final.csv",
    #               "~/Desktop/Geospatial/2026_data/po_2026_final.csv"]

    # all_trees = pd.DataFrame()
    # for file_path in files_list:
        
    #     # Combine all files into a single dataframe
    #     df = pd.read_csv(file_path)

    #     # Add a site id column based on the filename
    #     site_id = os.path.basename(file_path).split('_')[0]  # Extract the site id from the filename
    #     df['site_id'] = site_id

    #     all_trees = pd.concat([all_trees, df], ignore_index=True)   

    #     # drop geometry columns if they exist
    #     geometry_cols = ['geometry', 'geom']
    #     all_trees = all_trees.drop(columns=[col for col in geometry_cols if col in all_trees.columns], errors='ignore')

    # all_trees.to_csv("~/Desktop/Geospatial/2026_data/combined_2026_predictions_clean.csv", index=False)

    # ---------------------------------------------------------
    # PARALLEL TRACKING: one worker process per site
    # ---------------------------------------------------------
    BASE_DIR = "~/Desktop/Geospatial/Clean_Data/full_data_out"
    OUTPUT_DIR = BASE_DIR

    site_files = discover_site_files(BASE_DIR)
    if not site_files:
        print(f"No '{{id}}_YYYY_full.csv' files found under {BASE_DIR}")
    else:
        print(f"Discovered {len(site_files)} sites: {', '.join(sorted(site_files))}")
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        max_workers = min(len(site_files), os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_site, site, files, OUTPUT_DIR): site
                for site, files in site_files.items()
            }
            for future in as_completed(futures):
                site = futures[future]
                try:
                    sid, out_path, n_rows = future.result()
                    print(f"[{sid}] DONE: {n_rows} rows -> {out_path}")
                except Exception as exc:
                    print(f"[{site}] FAILED: {exc}")

    print("=== SCRIPT EXECUTION COMPLETE ===")
