import torch
import rasterio
from rasterio.windows import Window, from_bounds, transform
from rasterio.features import shapes
from shapely.geometry import shape
import geopandas as gpd
import pandas as pd
import numpy as np
from segment_anything import sam_model_registry, SamPredictor
import math
from tqdm import tqdm
from scipy.stats import linregress
import os
from rasterio.features import rasterize
from matplotlib import pyplot as plt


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

def evaluate_true_biomass(
    new_gt_shapefile: str, 
    sam_csv: str, 
    merge_column: str = 'box_id',
    sam_area_col: str = 'crown_area_sqm'
):
    """
    Extract areas from ground truth shapefile and run a linear regression for accuracy assessment
    """

    # Preprocess and extracting area
    if not os.path.exists(new_gt_shapefile):
        raise FileNotFoundError(f"Cannot find new ground truth shapefile at: {new_gt_shapefile}")
    
    gt_gdf = gpd.read_file(new_gt_shapefile)
    
    # Dynamically calculate mathematical area (assumes metric CRS)
    gt_gdf['true_area_sqm'] = gt_gdf.geometry.area

    gt_clean = gt_gdf[[merge_column, 'label', 'true_area_sqm']].copy()

    # DATA ALIGNMENT (MERGE)
    if not os.path.exists(sam_csv):
        raise FileNotFoundError(f"Cannot find SAM CSV at: {sam_csv}")
    
    sam_df = pd.read_csv(sam_csv)

    # Force absolute type conformity to prevent object/int64 crashes
    gt_clean[merge_column] = gt_clean[merge_column].astype(str)
    sam_df[merge_column] = sam_df[merge_column].astype(str)

    df = pd.merge(gt_clean, sam_df, on=merge_column, how='inner')
    df = df.dropna(subset=['true_area_sqm', sam_area_col])
    print(f"Successfully aligned {len(df)} discrete tree crowns.\n")

    # STATISTICAL REGRESSION & PLOTTING
    fig, ax = plt.subplots(figsize=(10, 8))
    color_map = {'Alive': '#2ca02c', 'Dead': '#d62728'} 
    
    # 1:1 Line 
    max_val = max(df['true_area_sqm'].max(), df[sam_area_col].max())
    ax.plot([0, max_val], [0, max_val], 'k--', lw=2, zorder=1, label='1:1 Line (Perfect Model)')

    print("="*50)
    print("FINAL REGRESSION STATISTICS (Square Meters)")
    print("="*50)

    # Use 'label_x' if pandas appended a suffix during the merge, otherwise use 'label'
    label_col = 'label_x' if 'label_x' in df.columns else 'label'

    for label in df[label_col].unique():
        class_data = df[df[label_col] == label]
        if class_data.empty: continue
        
        # X Ground Truth, Y is SAM prediction
        x = class_data['true_area_sqm'].values
        y = class_data[sam_area_col].values
        color = color_map.get(label, '#1f77b4') 
        
        # Run OLS regression and calculate R-squared
        slope, intercept, r_value, p_value, std_err = linregress(x, y)
        r_squared = r_value ** 2
        
        print(f"Class: {label}")
        print(f"  Sample Size (n): {len(x)}")
        print(f"  R-squared:       {r_squared:.4f}")
        print(f"  Slope:           {slope:.4f} (1.0 = Perfect Scale)")
        print(f"  Intercept:       {intercept:.4f} $m^2$")
        print(f"  P-value:         {p_value:.4e}\n")

        ax.scatter(x, y, alpha=0.7, c=color, edgecolors='k', s=60, zorder=2, label=f'{label} (Raw Data)')
        
        x_line = np.array([0, x.max()])
        y_line = intercept + slope * x_line
        ax.plot(x_line, y_line, color=color, lw=2.5, zorder=3, 
                label=f'{label} Reg. ($R^2$={r_squared:.2f}, m={slope:.2f})')

    # Formatting
    ax.set_title("True vs Predicted Crown Area", fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel("Ground Truth Annotated Crown Area ($m^2$)", fontsize=13)
    ax.set_ylabel("SAM Predicted Area ($m^2$)", fontsize=13)
    
    ax.set_xlim(0, max_val * 1.05)
    ax.set_ylim(0, max_val * 1.05)
    ax.set_aspect('equal', adjustable='box') 
    
    ax.legend(loc='upper left', fontsize=11, frameon=True, shadow=True)
    ax.grid(True, linestyle='--', alpha=0.5, zorder=0)
    
    plt.tight_layout()
    plot_path = new_gt_shapefile.replace('.shp', '_true_area_regression.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Regression plot safely exported to: {plot_path}")
    plt.show()

if __name__ == "__main__":
    evaluate_true_biomass(
        new_gt_shapefile="~/Desktop/Geospatial/Monie_Bay/SAM/ground_truth_polygon.shp", 
        sam_csv="~/Desktop/Geospatial/Monie_Bay/SAM/mb_sam_clip_val_crown_areas_val.csv" 
    )



def evaluate_true_spatial_overlap(
    gt_shapefile: str,
    image_path: str,
    model_path: str = "models/sam_vit_h.pth",
    model_type: str = "vit_h",
    context_buffer_meters: float = 4.0
) -> pd.DataFrame:
    """
    Evaluates SAM 1 spatial overlap (IoU) against mathematically valid ground truth polygons.
    """
    # Optimization / device setup
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # 1. LOAD AND VALIDATE GROUND TRUTH
    if not os.path.exists(gt_shapefile):
        raise FileNotFoundError(f"Cannot find shapefile: {gt_shapefile}")

    gt_gdf = gpd.read_file(gt_shapefile)
    gt_gdf = gt_gdf[~gt_gdf.geometry.is_empty & gt_gdf.geometry.notna()]

    if gt_gdf.geom_type.isin(['LineString', 'MultiLineString']).any():
        raise TypeError("CRITICAL: Shapefile contains lines. IoU requires Polygons.")

    print(f"Loaded {len(gt_gdf)} valid ground truth polygons. Initializing SAM ({model_type}) on {device}...")
    
    sam = sam_model_registry[model_type](checkpoint=model_path)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    # We test baseline box and a 15% dilation to test effect of different box sizes on IoU
    dilation_levels = [0.0, 0.15]
    results = []

    # 2. EVALUATION LOOP
    with rasterio.open(image_path) as src:
        transform = src.transform
        img_width = src.width
        img_height = src.height
        
        if src.crs != gt_gdf.crs:
            print(f"Reprojecting Ground Truth ({gt_gdf.crs}) to match Image ({src.crs})")
            gt_gdf = gt_gdf.to_crs(src.crs)

        for index, row in tqdm(gt_gdf.iterrows(), total=len(gt_gdf), desc="Computing Tensors"):
            geom = row['geometry']
            label = row.get('label', 'Unknown')
            poly_id = row.get('box_id', index)

            minx, miny, maxx, maxy = geom.bounds
            box_width = maxx - minx
            box_height = maxy - miny

            for dilation in dilation_levels:
                d_minx = minx - (box_width * (dilation / 2))
                d_maxx = maxx + (box_width * (dilation / 2))
                d_miny = miny - (box_height * (dilation / 2))
                d_maxy = maxy + (box_height * (dilation / 2))

                chip_xmin = d_minx - context_buffer_meters
                chip_ymin = d_miny - context_buffer_meters
                chip_xmax = d_maxx + context_buffer_meters
                chip_ymax = d_maxy + context_buffer_meters

                window = from_bounds(chip_xmin, chip_ymin, chip_xmax, chip_ymax, transform)
                
                # Boundary clamping
                col_off = max(0, math.floor(window.col_off))
                row_off = max(0, math.floor(window.row_off))
                width = max(0, min(img_width - col_off, math.ceil(window.width)))
                height = max(0, min(img_height - row_off, math.ceil(window.height)))
                
                if width <= 0 or height <= 0:
                    continue
                
                valid_window = Window(col_off, row_off, width, height)
                chip_transform = src.window_transform(valid_window)

                # Extract RGB chip
                chip_np = src.read([1, 2, 3], window=valid_window)
                chip_hwc = np.transpose(chip_np, (1, 2, 0))

                inv_transform = ~chip_transform
                px0, py0 = inv_transform * (d_minx, d_miny)
                px1, py1 = inv_transform * (d_maxx, d_maxy)
                
                box_chip_relative = np.array([
                    min(px0, px1), min(py0, py1), max(px0, px1), max(py0, py1)
                ], dtype=np.float32)

                # SAM Prediction
                predictor.set_image(chip_hwc)
                masks, scores, _ = predictor.predict(
                    box=box_chip_relative,
                    multimask_output=False
                )
                sam_mask = masks[0]

                # Rasterize Polygon to Boolean Mask
                gt_mask = rasterize(
                    [(geom, 1)], 
                    out_shape=(height, width), 
                    transform=chip_transform, 
                    fill=0, 
                    dtype='uint8'
                ).astype(bool)

                # Compute Pixel Metrics
                intersection = np.logical_and(sam_mask, gt_mask).sum()
                union = np.logical_or(sam_mask, gt_mask).sum()
                iou = intersection / union if union > 0 else 0.0
                
                gt_area_pixels = gt_mask.sum()
                sam_area_pixels = sam_mask.sum()
                rae = abs(sam_area_pixels - gt_area_pixels) / gt_area_pixels if gt_area_pixels > 0 else float('inf')

                results.append({
                    'poly_id': poly_id,
                    'label': label,
                    'dilation_factor': dilation,
                    'iou': iou,
                    'rae': rae
                })

    # 3. AGGREGATE AND REPORT
    results_df = pd.DataFrame(results)
    
    print("\n" + "="*50)
    print("TRUE SPATIAL OVERLAP (IoU) RESULTS")
    print("="*50)
    
    summary = results_df.groupby(['label', 'dilation_factor'])[['iou', 'rae']].mean().reset_index()
    
    for label in summary['label'].unique():
        print(f"\nClass: {label}")
        print("-" * 30)
        class_data = summary[summary['label'] == label]
        for _, row in class_data.iterrows():
            dilation_pct = int(row['dilation_factor'] * 100)
            print(f"Box Dilation +{dilation_pct}% | Mean IoU: {row['iou']:.4f} | Mean RAE: {row['rae']:.4f}")
            
    output_csv = gt_shapefile.replace('.shp', '_true_iou_metrics.csv')
    results_df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"\nRaw metrics exported to: {output_csv}")

    return results_df

# Run the script when file is executed directly
if __name__ == "__main__":
    df = process_sam1_crowns_chipped(
        csv_path="~/Desktop/Geospatial/Monie_Bay/SAM/mb_sam_clip_val.csv",
        image_path="~/Desktop/Geospatial/Tiles/Monie_Bay/Monie_06_2025.tif",
        shapefile_outpath="~/Desktop/Geospatial/Monie_Bay/SAM/mb_sam_crowns_4.shp",
        model_path="~/Documents/dev/Treedetect/models/sam_vit_h.pth",
        model_type="vit_h",
        context_buffer_meters=4.0
    )

    df = evaluate_true_spatial_overlap(
        gt_shapefile="~/Desktop/Geospatial/Monie_Bay/SAM/ground_truth_polygon.shp",
        image_path="~/Desktop/Geospatial/Tiles/Monie_Bay/Monie_06_2025.tif",
        model_path="~/Documents/dev/Treedetect/models/sam_vit_h.pth"
    )