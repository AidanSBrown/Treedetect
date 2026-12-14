import math

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.features import shapes
from rasterio.windows import Window, from_bounds
from segment_anything import SamPredictor, sam_model_registry
from shapely.geometry import shape
from tqdm import tqdm


def process_sam1_crowns_chipped(
    csv_path: str, 
    image_path: str, 
    shapefile_outpath: str, 
    model_path: str = "models/sam_vit_h.pth",
    model_type: str = "vit_h",
    context_buffer_meters: float = 2.0  # Gives SAM visual context around the tree box
) -> pd.DataFrame:
    """
    Processes bounding boxes by extracting high-res image clips of each tree.
    """

    # Determine the best available device for inference, useful for using GPU acceleration if available.
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        print("WARNING: Executing on CPU.")

    
    # PREPROCESSING
    df = pd.read_csv(csv_path)

    if 'label' not in df.columns:
        df['label'] = 'Unknown'

    # Drop rows with missing coordinate data 
    coord_cols = ['xmin', 'ymin', 'xmax', 'ymax']
    df[coord_cols] = df[coord_cols].apply(pd.to_numeric, errors='coerce')
    df.dropna(subset=coord_cols, inplace=True)

    if df.empty:
        raise ValueError("DataFrame is empty after dropping NaNs.")

    # Map string labels to integer IDs for the mask
    unique_labels = df['label'].unique()
    id_to_label = {idx + 1: label for idx, label in enumerate(unique_labels)}
    label_to_id = {label: idx + 1 for idx, label in enumerate(unique_labels)}
    df['label_id'] = df['label'].map(label_to_id)
  
    # MODEL INITIALIZATION
    sam = sam_model_registry[model_type](checkpoint=model_path)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    # Open image with rasterio to get important metadata
    with rasterio.open(image_path) as src:
        transform = src.transform
        crs = src.crs
        img_width = src.width
        img_height = src.height
        
        pixel_area = abs(transform[0] * transform[4])
        combined_mask = np.zeros((img_height, img_width), dtype='int32')
        
        mask_areas_sqm = []

        # Loop over each row in the dataframe, use TQDM package for progress bar 
        for index, row in tqdm(df.iterrows(), total=len(df), desc="Segmenting Crowns", unit="chip"):

            # Extract the original geographic bounding box for each tree, our csv's use UTM 18N coordinates
            geo_xmin, geo_ymin = row['xmin'], row['ymin']
            geo_xmax, geo_ymax = row['xmax'], row['ymax']
            label_id = row['label_id']

            # Check coordinate validity and enforce geometric minimums/maximums 
            true_xmin = min(geo_xmin, geo_xmax)
            true_xmax = max(geo_xmin, geo_xmax)
            true_ymin = min(geo_ymin, geo_ymax)
            true_ymax = max(geo_ymin, geo_ymax)

            # Expand geographic bounds to give SAM surrounding visual context
            chip_xmin = true_xmin - context_buffer_meters
            chip_ymin = true_ymin - context_buffer_meters
            chip_xmax = true_xmax + context_buffer_meters
            chip_ymax = true_ymax + context_buffer_meters

            # Convert geographic chip bounds to a rasterio Window
            window = from_bounds(chip_xmin, chip_ymin, chip_xmax, chip_ymax, transform)
            
            # Snap window to valid integer pixel coordinates and constrain to image bounds
            # SAM uses pixel coordinates, so we need to ensure the window is properly aligned 
            col_off = max(0, math.floor(window.col_off))
            row_off = max(0, math.floor(window.row_off))
            width = min(img_width - col_off, math.ceil(window.width))
            height = min(img_height - row_off, math.ceil(window.height))
            
            valid_window = Window(col_off, row_off, width, height)

            # Read the small chip into memory for SAM processing
            chip_np = src.read([1, 2, 3], window=valid_window)
            chip_hwc = np.transpose(chip_np, (1, 2, 0))

            # Transform the original geographic box into chip-relative pixel coordinates
            inv_transform = ~src.window_transform(valid_window)
            px0, py0 = inv_transform * (geo_xmin, geo_ymin)
            px1, py1 = inv_transform * (geo_xmax, geo_ymax)
            
            box_chip_relative = np.array([
                min(px0, px1), min(py0, py1), max(px0, px1), max(py0, py1)
            ], dtype=np.float32)

            # Process the high-res chip
            predictor.set_image(chip_hwc)
            masks, _, _ = predictor.predict(
                box=box_chip_relative,
                multimask_output=False
            )
            
            local_mask = masks[0]
            mask_areas_sqm.append(np.sum(local_mask) * pixel_area)

            # Map the local chip mask back into the global mask array
            global_row_start = row_off
            global_row_end = row_off + height
            global_col_start = col_off
            global_col_end = col_off + width

            # Extract the corresponding slice of the global mask
            global_slice = combined_mask[global_row_start:global_row_end, global_col_start:global_col_end]
            
            # Apply the local mask to the global slice where the mask is True
            global_slice[local_mask] = label_id

    # Add crown area in square meters to the dataframe
    df['crown_area_sqm'] = mask_areas_sqm

   
    # Export to shapefile
    print("Vectorizing complete raster mask...")
    shapes_gen = shapes(combined_mask, mask=(combined_mask > 0), transform=transform)

    records = [
        {"geometry": shape(geom), "properties": {"label": id_to_label.get(int(val), "Unknown")}}
        for geom, val in shapes_gen if geom
    ]

    gdf = gpd.GeoDataFrame.from_features(records, crs=crs)
    gdf.to_file(shapefile_outpath)

    # Save the updated dataframe with crown areas back to CSV
    updated_csv_path = csv_path.replace('.csv', '_crown_areas_val.csv')
    df.to_csv(updated_csv_path, index=False)
    
    return df


