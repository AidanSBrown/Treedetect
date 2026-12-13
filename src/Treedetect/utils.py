# from deepforest.utilities import boxes_to_shapefile
import json
import math
import os
import shutil
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import rasterio
from PIL import Image
from rasterio.windows import Window
from rasterstats import zonal_stats
from shapely.geometry import box

# from Treedetect.classes import InputTraining
from Treedetect.fcc import add_fcc_to_csv


def find_repo_root(marker="pyproject.toml", start=None):
    """
    Walk up from `start` (default: the current working directory) until a directory
    containing `marker` is found, and return it as a Path. Lets notebooks and scripts
    locate the repo root (and its data/ folder) without hardcoding an absolute path.

    Args:
        marker (str): filename that marks the repo root (default 'pyproject.toml').
        start (str | Path | None): where to start searching (default: cwd).

    Returns:
        pathlib.Path: the directory containing `marker`.
    """
    start = Path(start).resolve() if start else Path.cwd().resolve()
    for d in (start, *start.parents):
        if (d / marker).exists():
            return d
    raise FileNotFoundError(f"repo root containing '{marker}' not found above {start}")


def split_raster_into_patches(input_raster_path, output_dir, real_world_patch_size_m=50):
    """
    Split a raster image into patches based on a specified real-world size in meters.

    Args:
        input_raster_path (str): Path to the input raster file (e.g., .tif).
        output_dir (str): Directory to save the output patches.
        real_world_patch_size_m (int): Desired size of each patch in meters.
    """

    with rasterio.open(input_raster_path) as src:
        # Get the ground sampling distance (GSD)
        gsd = src.transform[0]
        if gsd <= 0:
            raise ValueError("Could not determine a valid GSD from the raster.")
                
        # Calculate patch size in pixels
        patch_size_px = math.ceil(real_world_patch_size_m / gsd)
        print(f"Input Raster: {os.path.basename(input_raster_path)}")
        print(f"GSD: {gsd:.4f} m/pixel")
        print(f"Real-world patch size: {real_world_patch_size_m}m")
        print(f"Calculated patch size: {patch_size_px}x{patch_size_px} pixels")

        # Get the base filename for output files
        base_filename = os.path.splitext(os.path.basename(input_raster_path))[0]

        # Iterate over the raster and create patches
        for col in range(0, src.width, patch_size_px):
            for row in range(0, src.height, patch_size_px):
                # Define the window to read
                window = Window(col, row, patch_size_px, patch_size_px)
                
                # Read the data from the window
                # Note: This assumes a 3-band RGB raster. Modify if different.
                # If the raster has an alpha band (4 bands), read only the first 3 (RGB).
                patch_data = src.read((1, 2, 3), window=window)

                # Skip empty patches (common at the edges)
                if np.all(patch_data == 0) or np.all(patch_data == src.nodata):
                    continue

                # Convert raster data (e.g., uint16) to 8-bit image format (0-255)
                # This is a simple scaling. More complex methods may be needed depending on your raster's bit depth and value range.
                if patch_data.dtype != 'uint8':
                    # Transpose from (band, row, col) to (row, col, band) for Pillow
                    patch_data_rescaled = np.transpose(patch_data, (1, 2, 0))
                    # Basic min-max scaling per channel for visualization
                    for i in range(patch_data_rescaled.shape[2]):
                       band = patch_data_rescaled[:, :, i]
                       min_val, max_val = np.min(band), np.max(band)
                       if max_val > min_val:
                           patch_data_rescaled[:, :, i] = ((band - min_val) / (max_val - min_val) * 255).astype(np.uint8)
                       else:
                           patch_data_rescaled[:, :, i] = np.zeros_like(band, dtype=np.uint8)
                    img = Image.fromarray(patch_data_rescaled.astype(np.uint8))
                else:
                    img = Image.fromarray(np.transpose(patch_data, (1, 2, 0)))

                # Save the patch as a standard image file
                patch_filename = f"{base_filename}_patch_{row}_{col}.png"
                output_path = os.path.join(output_dir, patch_filename)
                img.save(output_path)

    print(f"\nFinished creating patches in '{output_dir}'.")


# compute_iou and get_centroid now live in geometry.py (imported above) --
# single source of truth, re-exported here for backward compatibility.


def alphabandconvert(image_path,
                     save_path=False):
    """
    Read an image as an RGB numpy array (H x W x 3), dropping an alpha or extra band.

    Args:
        image_path (str): path to the image or orthomosaic.
        save_path (str): optional path to also save the 3-band image.

    Returns:
        numpy.ndarray in RGB channel order (the order the crop classifier expects).
    """
    image = Image.open(image_path)

    if len(image.getbands()) > 3:
        image = image.convert('RGB')

    if save_path:
        image.save(save_path)

    numpy_array = np.array(image)
    # numpy_array = cv2.cvtColor(numpy_array, cv2.COLOR_RGB2BGR)

    return numpy_array


def ls_json_to_deepforest(json_path: str, output_csv_path: str) -> pd.DataFrame:
    """
    Parses a Label Studio JSON export into a DeepForest-compliant CSV.
    Converts relative percentage coordinates to absolute pixel values.
    """
    with open(json_path) as file:
        data = json.load(file)

    rows = []

    for task in data:
        # Isolate the filename from Label Studio's internal pathing
        raw_image_path = task.get('image', '')
        if not raw_image_path and 'file_upload' in task:
            raw_image_path = task['file_upload']
            
        image_name = os.path.basename(raw_image_path)

        # remove preceeding text before - in image_name, ex removing cb7611cf- (this is a relic of label studio)
        if '-' in image_name:
            image_name = image_name.split('-', 1)[-1]

        for annotation in task.get('annotations', []):
            for result in annotation.get('result', []):
                # Isolate bounding box geometries, ignore other annotation types
                if result.get('type') != 'rectanglelabels':
                    continue
                
                original_width = result['original_width']
                original_height = result['original_height']
                val = result['value']
                
                # Execute conversion from percentage to absolute pixels
                xmin = int((val['x'] / 100.0) * original_width)
                ymin = int((val['y'] / 100.0) * original_height)
                xmax = int(xmin + ((val['width'] / 100.0) * original_width))
                ymax = int(ymin + ((val['height'] / 100.0) * original_height))
                
                # Extract class label, default to 'Tree' if missing
                label = val['rectanglelabels'][0] if val.get('rectanglelabels') else 'Tree'
                
                # Extract score if dealing with model pre-annotations, default to 1.0 for manual
                score = result.get('score', 1.0)

                rows.append({
                    'image_path': image_name,
                    'xmin': xmin,
                    'ymin': ymin,
                    'xmax': xmax,
                    'ymax': ymax,
                    'label': label,
                    'score': score
                })

    # Enforce strict column ordering for DeepForest
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[['image_path', 'xmin', 'ymin', 'xmax', 'ymax', 'label', 'score']]
        df.to_csv(output_csv_path, index=False)
        print(f"Successfully exported {len(df)} annotations to {output_csv_path}")
    else:
        print("Warning: No valid bounding boxes found in the JSON file.")
        
    return df


def removemarsh(marshshp, tile_path, csv=None, df=None, plotverify=False):
    """
    Remove marsh predictions with your predictions csv and marsh shp file

    args:
        csv: Path to csv file of predictions
        marshshp: Path to shp file of marsh, or other areas where predictions should be taken out
        tile_path: Needed to get bounds to flip
        plotverify: Plot the shp and predictions together to ensure correct orientation
    returns:
        dataframe of trimmer predictions
    """

    # Load tree predictions (assuming you have a CSV file with coordinates)
    df_predictions = pd.read_csv(csv) if csv else df

    bbox_cols = ['xmin', 'ymin', 'xmax', 'ymax']
    df_predictions = df_predictions.dropna(subset=bbox_cols).copy()

    df_predictions['geometry'] = df_predictions.apply(
        lambda row: box(row['xmin'], row['ymin'], row['xmax'], row['ymax']), axis=1)

    gdf_predictions = gpd.GeoDataFrame(df_predictions, geometry='geometry', crs="EPSG:32618")

    marsh_area = gpd.read_file(marshshp)
    marsh_area.set_crs("EPSG:32618", inplace=True)

    predictions_in_marsh_indices = []

    if plotverify:
        _, ax = plt.subplots(1, 1, figsize=(10, 10))
        marsh_area.plot(ax=ax, color='blue', alpha=0.3, label='Marsh')
        gdf_predictions.plot(ax=ax, color='red', alpha=0.5, markersize=5, label='Predictions')
        plt.legend()
        plt.show()

    for marsh_geom in marsh_area['geometry']:
        for idx, pred in gdf_predictions.iterrows():
            if pred['geometry'].within(marsh_geom):
                predictions_in_marsh_indices.append(idx)

    filtered_predictions = gdf_predictions.drop(predictions_in_marsh_indices)

    print("Number of predictions filtered out:", len(predictions_in_marsh_indices))

    # Save filtered predictions to CSV
    filtered_predictions = filtered_predictions.drop(columns=['geometry', 'flipymin', 'flipymax'], errors='ignore')
    return filtered_predictions


def predictionsinzone(zoneshp, csv=None, df_predictions = None, plotverify=False):
    """
    Keep only predictions that are within a specified zone (shapefile)

    args:
        csv: Path to csv file of predictions
        zoneshp: Path to shapefile of zone to filter predictions by
    returns:
        df: Predictions in the zone
    """

    if csv:
        df_predictions = pd.read_csv(csv)

    df_predictions['geometry'] = df_predictions.apply(
    lambda row: box(row['xmin'], row['ymin'], row['xmax'], row['ymax']), axis=1
)

    zone_area = gpd.read_file(zoneshp)

    predictions_in = []

    for marsh_geom in zone_area['geometry']:
        for idx, pred in df_predictions.iterrows():
            if pred['geometry'].within(marsh_geom):
                predictions_in.append(pred)

    print("Number of predictions in zone:", len(predictions_in))
    predictions_in = pd.DataFrame(predictions_in)
    predictions_in = predictions_in.drop(columns=['geometry'], errors='ignore')
    return predictions_in


def csvannotoshp(csv_path=None, 
                 df=None,
                 output_path=None, 
                 image_path=None, 
                 flip_y=False):
    """"Specify image_path if needing to flip bounds when using QGIS"""
    csv = pd.read_csv(csv_path) if csv_path else df

    csv = csv.dropna(subset=['xmin', 'ymin', 'xmax', 'ymax'])

    if flip_y:
        with rasterio.open(image_path) as src:
            bounds = src.bounds
        ymin, ymax = bounds[1], bounds[3]

        csv['ymin'] = ymax - csv['ymin'] + ymin
        csv['ymax'] = ymax - csv['ymax'] + ymin

    box_geoms = []

    for _, row in csv.iterrows():
        box_geom = box(row['xmin'], row['ymin'], row['xmax'], row['ymax'])
        box_geoms.append(box_geom)

    gdf = gpd.GeoDataFrame(csv, geometry=box_geoms, crs="EPSG:32618")
    gdf.to_file(filename=output_path, driver='ESRI Shapefile')

# # # # Convert shapefile to csv # # # #

# gdf = gpd.read_file(input_shp)
# gdf.drop(columns='geometry').to_csv(output_csv, index=False)
# print(f"File saved to: {output_csv}")




def patch_size_from_raster(raster_path):
    """
    Get the patch size from a raster file based on its ground sampling distance (GSD).
    
    Args:
        raster_path (str): Path to the raster file.
        
    Returns:
        int: Patch size in pixels.
    """
    with rasterio.open(raster_path) as src:
        gsd = src.transform[0]  # Ground sampling distance in meters per pixel
        print(f"Raster GSD: {gsd:.4f} m/pixel")
        patch_size_m = 50  # Desired patch size in meters, this is hardcoded for my use case, but can be parameterized
        patch_size_px = math.ceil(patch_size_m / gsd)
        return patch_size_px



def classify_shrub(csv = None, df = None, shrub_height_threshold=10):
    """
    Classify trees as shrubs or not based on height threshold.
    Using vectorized operations for better performance and reliability.
    """
    if csv:
        df = pd.read_csv(csv)
    
    df['veg_class'] = 'tree'

    df.loc[df['canopy_height'] < shrub_height_threshold, 'veg_class'] = 'shrub'
    df.loc[(df['canopy_height'] < 0) | df['canopy_height'].isna(), 'veg_class'] = 'unknown'

    if csv:
        df.to_csv(csv, index=False)
    print(f"Classification complete. Threshold used: {shrub_height_threshold:.2f}m")
    return df



def getelevation(dem_path, df=None, csv_path=None, predictionscrs="EPSG:32618"):
    """
    Get and append elevations for a tree from DEM file.
    """
    bbox_df = pd.read_csv(csv_path) if csv_path else df.copy()   # copy: no setting-with-copy warnings

    demcrs = rasterio.open(dem_path).crs.to_string()
    print(f"DEM CRS: {demcrs}, Predictions CRS: {predictionscrs}")

    # Prepare transformer if needed
    if predictionscrs != demcrs:
        predictproj = pyproj.CRS(predictionscrs)
        demproj = pyproj.CRS(demcrs)
        transformer = pyproj.Transformer.from_crs(predictproj, demproj, always_xy=True)
    else:
        transformer = None

    # Compute projected bounding boxes
    def convert_bbox(row):
        xmin, ymin, xmax, ymax = row['xmin'], row['ymin'], row['xmax'], row['ymax']
        if transformer:
            xmin_proj, ymin_proj = transformer.transform(xmin, ymin)
            xmax_proj, ymax_proj = transformer.transform(xmax, ymax)
        else:
            xmin_proj, ymin_proj = xmin, ymin
            xmax_proj, ymax_proj = xmax, ymax
        return xmin_proj, ymin_proj, xmax_proj, ymax_proj

    bbox_df[['xmin_proj', 'ymin_proj', 'xmax_proj', 'ymax_proj']] = bbox_df.apply(
        convert_bbox, axis=1, result_type='expand'
    )

    with rasterio.open(dem_path) as dem:
        def get_single_elevation(xmin, ymin, xmax, ymax):
            try:
                # elevation at the crown's centre pixel
                center_x = (xmin + xmax) / 2
                center_y = (ymin + ymax) / 2
                
                # Check boundaries before indexing to prevent crashes
                r, c = dem.index(center_x, center_y)
                if r < 0 or c < 0 or r >= dem.shape[0] or c >= dem.shape[1]:
                    return np.nan
                
                # We default to extracting the center point window for consistency
                elevation = dem.read(1, window=((r, r + 1), (col_start := c, col_start + 1)))
                if elevation.size > 0:
                    val = float(elevation[0, 0])
                    return val if val != dem.nodata else np.nan
                return np.nan
            except Exception:
                # Graceful handling for out-of-bounds coordinate math
                return np.nan

        bbox_df['elevation'] = bbox_df.apply(
            lambda row: get_single_elevation(
                row['xmin_proj'],
                row['ymin_proj'],
                row['xmax_proj'],
                row['ymax_proj']
            ),
            axis=1
        )

    # Clean up spatial scratch columns
    bbox_df.drop(columns=['xmin_proj', 'ymin_proj', 'xmax_proj', 'ymax_proj', 'geometry'], inplace=True, errors='ignore')
    return bbox_df

def _outside(points, bounds):
    """True for point geometries that fall outside a raster's bounds."""
    x, y = points.geometry.x.to_numpy(), points.geometry.y.to_numpy()
    return (x < bounds.left) | (x > bounds.right) | (y < bounds.bottom) | (y > bounds.top)


def height_from_chm(chm_path, csv_path = None, df = None, save = False):
    """
    Canopy height (m) at each crown's centre, from a canopy-height raster (a CHM, or a DSM whose floor is set to 0).

    Args:
        chm_path (str): canopy-height raster.
        csv_path (str): CSV of crown boxes (or pass df).
        df (pd.DataFrame): crown boxes (xmin, ymin, xmax, ymax).
        save (bool): also overwrite csv_path with the result.

    Returns:
        The DataFrame with a ``canopy_height`` column; NaN off the raster, on nodata and on the float32 nodata sentinel.
    """
    try:
        df = pd.read_csv(csv_path) if csv_path else df

        # Calculate centroids
        df['centroid_x'] = (df['xmin'] + df['xmax']) / 2
        df['centroid_y'] = (df['ymin'] + df['ymax']) / 2

        # Create GeoDataFrame
        gdf = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(df['centroid_x'], df['centroid_y']),
            crs='EPSG:32618'
        )

        with rasterio.open(chm_path) as chm:
            chm_crs = chm.crs

            if gdf.crs != chm_crs:
                print(f"Reprojecting from {gdf.crs} to {chm_crs}")
                gdf = gdf.to_crs(chm_crs)

            # Extract height statistics
            zs = zonal_stats(gdf, chm_path, stats=['max'])
            # NaN where there is no measurement: off the raster (rasterstats pads with 0 there), on declared
            # nodata (None), or on the float32 nodata sentinel (-3.4e38) some DSMs leak without declaring it
            h = np.array([stat['max'] if stat['max'] is not None else np.nan for stat in zs], dtype=float)
            h[h < -1e30] = np.nan
            h[_outside(gdf, chm.bounds)] = np.nan
            df['canopy_height'] = h

        # Cleanup and save
        df.drop(columns=['centroid_x', 'centroid_y'], inplace=True)

        if save:
            df.to_csv(csv_path, index=False)
        return df

    except Exception as e:
        print(f"Error processing heights: {e}")
        return None
    
def marsh_distance(marshdistpath, csv_path = None, df = None, save = False):
    
    """
    Distance to marsh (m) at each crown's centre, from a distance-to-marsh raster.

    Args:
        marshdistpath (str): distance-to-marsh raster (m), e.g. a Euclidean distance from mapped marsh.
        csv_path (str): CSV of crown boxes (or pass df).
        df (pd.DataFrame): crown boxes (xmin, ymin, xmax, ymax).
        save (bool): also overwrite csv_path with the result.

    Returns:
        The DataFrame with a ``marsh_dist`` column; NaN for crowns off the raster or on nodata.
    """
    try:
        df = pd.read_csv(csv_path) if csv_path else df

        # Calculate centroids
        df['centroid_x'] = (df['xmin'] + df['xmax']) / 2
        df['centroid_y'] = (df['ymin'] + df['ymax']) / 2

        # Create GeoDataFrame
        gdf = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(df['centroid_x'], df['centroid_y']),
            crs='EPSG:32618'
        )

        with rasterio.open(marshdistpath) as chm:
            chm_crs = chm.crs

            if gdf.crs != chm_crs:
                print(f"Reprojecting from {gdf.crs} to {chm_crs}")
                gdf = gdf.to_crs(chm_crs)

            # Extract distance statistics
            zs = zonal_stats(gdf, marshdistpath, stats=['max'])
            # NaN (not 0) where the crown is off the raster or on nodata: 0 would read as 'in the marsh'
            d = np.array([stat['max'] if stat['max'] is not None else np.nan for stat in zs], dtype=float)
            d[_outside(gdf, chm.bounds)] = np.nan
            df['marsh_dist'] = d

        # Cleanup and save
        df.drop(columns=['centroid_x', 'centroid_y'], inplace=True)
        
        if save:
            df.to_csv(csv_path, index=False)
        return df

    except Exception as e:
        print(f"Error processing heights: {e}")
        return None


def z_elevation(site, csv_path=None, df=None, datums=None):
    """
    Add the tidal elevation index Z* = (elevation - MSL) / (MHW - MSL) and a ``site_id`` column.

    Args:
        site (str): site id; selects the datums.
        csv_path (str): Path to CSV file (optional)
        df (pd.DataFrame): DataFrame to process (optional, but one needed).
        datums (dict): ``{site: (MSL, MHW)}`` in the DEM's vertical datum (m NAVD88 for the Gedan Lab
            sites). Defaults to the built-in table of the five study sites (2021-2025 means, NAVD88).

    Returns:
        pd.DataFrame: a fresh-indexed copy with ``site_id`` and ``z_elevation`` added.
    """
    if csv_path:
        df = pd.read_csv(csv_path)

    if datums is not None:
        if site not in datums:
            raise KeyError(f"no datums for site {site!r}; known: {sorted(datums)}")
        msl, mhw = datums[site]
        out = df.reset_index(drop=True).copy()
        out['site_id'] = site
        out['z_elevation'] = (out['elevation'] - msl) / (mhw - msl)
        return out

    from Treedetect.sites import DATUMS, MHHW  # the one copy of the study-site datums
    tidal_df = pd.DataFrame({'site_id': list(MHHW),
                             'msl_elevation': [DATUMS[k][0] for k in MHHW],
                             'mhw_elevation': [DATUMS[k][1] for k in MHHW],
                             'mhhw_elevation': [MHHW[k] for k in MHHW]})

    df['site_id'] = site
    combined_df = pd.merge(df, tidal_df, left_on='site_id', right_on='site_id', how='left')

    # Use combined_df['elevation'], NOT df['elevation']: pd.merge returns a fresh 0..n-1 index, so
    # subtracting df['elevation'] (which keeps the caller's original/filtered index) aligns by label
    # and yields all-NaN whenever df was a filtered slice. That was the empty-z_elevation bug.
    combined_df['z_elevation'] = (combined_df['elevation'] - combined_df['msl_elevation']) / \
                                 (combined_df['mhw_elevation'] - combined_df['msl_elevation'])

    # keep site_id (identity column); only drop the tidal helper columns
    combined_df.drop(columns=['msl_elevation', 'mhw_elevation', 'mhhw_elevation'], inplace=True)

    return combined_df

def preprocess(csv, chm_path = None, dtm_path = None, img_path = None, dem = None, site = None, outpath = None, shrub_height_threshold = 10, datums=None):
    """
    Add per-crown attributes to a CSV of georeferenced crown boxes and write the result.

    Prefer ``Treedetect.pipeline.georeference_site_year``, which also georeferences and filters.

    Args:
        csv (str): CSV of georeferenced crown boxes.
        chm_path (str): canopy-height raster -> canopy_height (and veg_class).
        dtm_path (str): distance-to-marsh raster (not a terrain model) -> marsh_dist.
        img_path (str): RGB orthomosaic -> fcc_score (canopy greenness).
        dem (str): bare-earth DEM -> elevation.
        site (str): site id for Z*.
        outpath (str): where to write; default overwrites csv.
        shrub_height_threshold (float): height (m) below which a crown is a shrub.
        datums (dict): ``{site: (MSL, MHW)}`` for Z*; default: the built-in table (see z_elevation).
    """

    df = pd.read_csv(csv)
    print(df.head())

    if dem:
        df = getelevation(dem_path=dem, df=df)

    if chm_path:        
        df = height_from_chm(chm_path, df=df)

    if dtm_path:
        df = marsh_distance(dtm_path, df=df)

    if img_path:
        df = add_fcc_to_csv(df=df, rgb_path=img_path, output_csv=None)

    df = classify_shrub(df=df, shrub_height_threshold=shrub_height_threshold)
    df = z_elevation(site=site, df=df, datums=datums)

    if outpath:
        df.to_csv(outpath, index=False)
        print(f"Preprocessing complete. Updated CSV saved to: {outpath}")

    else:
        df.to_csv(csv, index=False)
        print(f"Preprocessing complete. Updated CSV saved to: {csv}")

    return df

def get_salinity(srp_path, df=None, csv_path=None, predictions_crs="EPSG:32618"):
    """
    Get and append salinity for a tree from a salinity raster.

    Args:
        srp_path (str): Path to the Salinity Raster Projection file.
        df (pd.DataFrame): DataFrame containing bounding boxes (xmin, ymin, xmax, ymax).
        csv_path (str): Optional path to load DataFrame from CSV.
        predictions_crs (str): The CRS of the input DataFrame coordinates.

    Returns:
        pd.DataFrame: The dataframe with a new 'salinity' column.
    """
    # 1. Load Data
    bbox_df = pd.read_csv(csv_path) if csv_path else df.copy()   # copy: no setting-with-copy warnings

    # 2. Check CRS and Initialize Transformer
    with rasterio.open(srp_path) as src:
        srp_crs = src.crs.to_string()
        raster_height = src.height
        raster_width = src.width
        nodata_val = src.nodata
    
    print(f"SRP CRS: {srp_crs}, Predictions CRS: {predictions_crs}")

    transformer = None
    if predictions_crs != srp_crs:
        # Transform FROM input (predictions) TO raster (srp)
        transformer = pyproj.Transformer.from_crs(
            predictions_crs, srp_crs, always_xy=True
        )

    # 3. Pre-calculate projected coordinates for the whole dataframe
    # This ensures all logic downstream happens in the Raster's CRS
    def project_coords(row):
        if transformer:
            # Transform corners
            xmin_p, ymin_p = transformer.transform(row['xmin'], row['ymin'])
            xmax_p, ymax_p = transformer.transform(row['xmax'], row['ymax'])
            # Re-order to ensure min/max are correct after rotation/projection
            return min(xmin_p, xmax_p), min(ymin_p, ymax_p), max(xmin_p, xmax_p), max(ymin_p, ymax_p)
        else:
            return row['xmin'], row['ymin'], row['xmax'], row['ymax']

    # Assign projected coordinates
    bbox_df[['x_min_p', 'y_min_p', 'x_max_p', 'y_max_p']] = bbox_df.apply(
        project_coords, axis=1, result_type='expand'
    )

    # 4. Extract Salinity
    # We open the file once and process the dataframe
    with rasterio.open(srp_path) as src:
        
        def extract_value(row):
            xmin, ymin, xmax, ymax = row['x_min_p'], row['y_min_p'], row['x_max_p'], row['y_max_p']

            # Get pixel indices
            try:
                row_start, col_start = src.index(xmin, ymax) # Top-Left
                row_stop, col_stop = src.index(xmax, ymin)   # Bottom-Right
            except Exception:
                return np.nan

            # Handle ordering (src.index can return inverted order depending on y-axis direction)
            r_min, r_max = min(row_start, row_stop), max(row_start, row_stop)
            c_min, c_max = min(col_start, col_stop), max(col_start, col_stop)

            # Clamp to image bounds to avoid errors
            r_min = max(0, r_min)
            c_min = max(0, c_min)
            r_max = min(raster_height, r_max)
            c_max = min(raster_width, c_max)

            # If window has 0 width/height (point or off-map), fallback or return NaN
            if r_max <= r_min or c_max <= c_min:
                return np.nan

            # Read the window
            window = Window.from_slices((r_min, r_max), (c_min, c_max))
            data = src.read(1, window=window).astype(float)

            # Mask invalid data
            if nodata_val is not None:
                valid_mask = np.isfinite(data) & (data > 0) & (data != nodata_val)
            else:
                valid_mask = np.isfinite(data) & (data > 0)

            if np.any(valid_mask):
                return float(np.nanmean(data[valid_mask]))
            
            return np.nan

        bbox_df['salinity'] = bbox_df.apply(extract_value, axis=1)

        # Replace non-positive salinity values with NaN
        bbox_df['salinity'] = bbox_df['salinity'].where(bbox_df['salinity'] > 0, np.nan)

        #extra temp fix, filter out rows without salinity values
        bbox_df = bbox_df.dropna(subset=['salinity'])

    # Cleanup temporary columns
    bbox_df.drop(columns=['x_min_p', 'y_min_p', 'x_max_p', 'y_max_p'], inplace=True)

    return bbox_df


def split_train_val(csv_in, val_frac=0.2, seed=67, outname = "live"):
    df = pd.read_csv(csv_in)
    imgs = df["image_path"].drop_duplicates().sample(frac=1, random_state=seed).tolist()
    n_val = round(len(imgs) * val_frac)
    val = set(imgs[:n_val])
    df[~df["image_path"].isin(val)].to_csv(os.path.join(os.path.dirname(csv_in), f"{outname}_train_new.csv"), index=False)
    df[df["image_path"].isin(val)].to_csv(os.path.join(os.path.dirname(csv_in), f"{outname}_val_new.csv"), index=False)
    print(f"{len(imgs) - n_val} train / {n_val} val images (seed={seed})")


def move_images_to_testset(image_paths, train_csv, test_csv, copy_images=True, dry_run=False):
    """
    Reallocate annotation rows for the given image(s) from a training csv to a
    testing csv, so they stop being trained on and start being evaluated on.

    Also copies the underlying image file(s) from the training image folder
    (dirname of train_csv) to the testing image folder (dirname of test_csv),
    since deepforest looks for images alongside whichever csv it's given -
    moving just the annotation rows without the image file would leave the
    testing csv pointing at a file that doesn't exist in that folder.

    args:
        image_paths: a single filename or list of filenames, matching the
            csvs' image_path column exactly (e.g. "Milford_2021_1.png")
        train_csv: source training annotations csv to remove rows from
        test_csv: destination testing annotations csv to append rows to
        copy_images: if True, copy (not move) the image file into the test
            folder; the original stays in the training folder but is no
            longer referenced by train_csv, so it won't be trained on
        dry_run: if True, only print what would happen, without writing
            anything

    Run this once per (train_csv, test_csv) pair - e.g. call it separately
    for the live and dead csvs if the same image should move for both.
    """
    if isinstance(image_paths, str):
        image_paths = [image_paths]
    image_paths = set(image_paths)

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    found = set(train_df["image_path"].unique()) & image_paths
    missing = image_paths - found
    if missing:
        print(f"Not found in {train_csv}, skipping: {sorted(missing)}")
    if not found:
        print("Nothing to move.")
        return

    to_move = train_df[train_df["image_path"].isin(found)]
    remaining_train = train_df[~train_df["image_path"].isin(found)]
    updated_test = pd.concat([test_df, to_move], ignore_index=True)

    if dry_run:
        print(f"Would move {len(to_move)} rows for {len(found)} image(s) from {train_csv} to {test_csv}:")
        for name in sorted(found):
            print(f"  {name}")
        return

    remaining_train.to_csv(train_csv, index=False)
    updated_test.to_csv(test_csv, index=False)

    if copy_images:
        train_dir = os.path.dirname(train_csv)
        test_dir = os.path.dirname(test_csv)
        for name in found:
            src = os.path.join(train_dir, name)
            dst = os.path.join(test_dir, name)
            if os.path.exists(src):
                shutil.copy2(src, dst)
            else:
                print(f"Warning: image file not found, csv row moved but image not copied: {src}")

    print(f"Moved {len(to_move)} rows for {len(found)} image(s) from {train_csv} to {test_csv}")


def merge_annotations(old_csv, new_csv, output_csv=None, dry_run=False):
    """
    Merge new_csv into old_csv, with new_csv taking full precedence for any
    image_path the two share: every one of old_csv's rows for a shared image
    is dropped and replaced by new_csv's rows for it, rather than combining
    both (which would double-count boxes for the same tree, or leave a
    stale/incomplete older annotation pass sitting alongside a newer one for
    the same image).

    Only keeps the standard deepforest schema
    (image_path, xmin, ymin, xmax, ymax, label) - extra columns in either
    file (e.g. a "score" column from an export tool) are dropped.

    args:
        old_csv: existing annotations csv to merge into
        new_csv: new annotations csv whose images take precedence
        output_csv: where to write the merged result (defaults to
            overwriting old_csv)
        dry_run: if True, only print a summary, without writing anything

    Returns the merged dataframe either way.
    """
    schema = ["image_path", "xmin", "ymin", "xmax", "ymax", "label"]
    old_df = pd.read_csv(old_csv)[schema]
    new_df = pd.read_csv(new_csv)[schema]

    old_images = set(old_df["image_path"].unique())
    new_images = set(new_df["image_path"].unique())
    overlap = old_images & new_images

    kept_old = old_df[~old_df["image_path"].isin(new_images)]
    merged = pd.concat([kept_old, new_df], ignore_index=True)

    output_csv = output_csv or old_csv

    print(f"{old_csv}: {len(old_df)} rows / {len(old_images)} images")
    print(f"{new_csv}: {len(new_df)} rows / {len(new_images)} images")
    print(f"Images in both (new wins): {len(overlap)}")
    print(f"Merged result: {len(merged)} rows / {merged['image_path'].nunique()} images -> {output_csv}")

    if dry_run:
        print("(dry run - nothing written)")
        return merged

    merged.to_csv(output_csv, index=False)
    return merged
