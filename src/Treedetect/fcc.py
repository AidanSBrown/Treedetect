import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from rasterio.enums import Resampling
import geopandas as gpd
from shapely.geometry import box
import matplotlib.pyplot as plt
from rasterio.windows import from_bounds
from rasterio.windows import Window
import matplotlib.patches as patches

def tile_spec_calibration(df, src, box_scale=0.6, percentile=75):
    """
    Samples all 'Alive' trees and pools pixels to find 
    the xth percentile of VDVI for trees in the entire tile.
    """
    alive_df = df[df['label'] == 'Alive'].copy()
    if len(alive_df) == 0:
        print("Warning: No 'Alive' labels found. Falling back to default baseline.")
        return 0.05 # Standard fallback for VDVI
    
    all_vdvi_pixels = []
    
    for _, row in alive_df.iterrows():
        try:
            # Pixel-aligned interior box logic
            map_w, map_h = abs(row['xmax']-row['xmin']), abs(row['ymax']-row['ymin'])
            center_x = min(row['xmin'], row['xmax']) + (map_w/2)
            center_y = min(row['ymin'], row['ymax']) + (map_h/2)
            row_idx, col_idx = src.index(center_x, center_y)
            
            p_w, p_h = max(2, int((map_w*box_scale)/src.res[0])), max(2, int((map_h*box_scale)/src.res[1]))
            win = Window(col_idx-(p_w//2), row_idx-(p_h//2), p_w, p_h)
            
            rgb = src.read([1,2,3], window=win, boundless=True, fill_value=0).astype(float)
            R, G, B = rgb
            vdvi = (2*G - R - B) / (2*G + R + B + 1e-6)
            
            data_mask = (R > 0) | (G > 0) | (B > 0)
            if np.any(data_mask):
                all_vdvi_pixels.extend(vdvi[data_mask].flatten())
        except Exception:
            continue
    
    return np.percentile(all_vdvi_pixels, percentile) if all_vdvi_pixels else 0.10


def add_fcc_to_csv(rgb_path, csv = None, df = None, box_scale=0.6, percentile=70, thresh_factor=0.45, output_csv=None):
    """
    Adds adaptive FCC scores to a CSV by calibrating against tile-specific 
    healthy tree baselines.

    Args:
        csv (str): Path to the CSV with tree annotations.
        rgb_path (str): Path to the RGB orthomosaic .tif file.
        box_scale (float): Scale factor for crown interior extraction.
        percentile (int): Percentile for healthy tree baseline.
        thresh_factor (float): Factor to derive adaptive threshold.
        output_csv (str): Optional path to save the updated CSV.
    """
    if csv:
        df = pd.read_csv(csv)
    else:
        df = df
        
    with rasterio.open(rgb_path) as src:
        # 1. TILE CALIBRATION
        # Establishes the 'Healthy Ceiling' based on all trees labeled 'Alive'
        print(f"Calibrating spectral baseline for {rgb_path.split('/')[-1]}...")
        healthy_ceiling = tile_spec_calibration(df, src, box_scale, percentile)
        adaptive_threshold = healthy_ceiling * thresh_factor
        print(f"Baseline (90th percentile): {healthy_ceiling:.3f}")
        print(f"Adaptive Threshold set to: {adaptive_threshold:.3f}")

        fcc_scores = []

        # 2. BATCH PROCESSING
        # We iterate through the original dataframe to maintain index order
        for idx, row in df.iterrows():
            # Handle rows with missing coordinates
            if pd.isna(row['xmin']):
                fcc_scores.append(np.nan)
                continue
                
            try:
                # Pixel-aligned extraction logic (matching visualization)
                map_w = abs(row['xmax'] - row['xmin'])
                map_h = abs(row['ymax'] - row['ymin'])
                center_x = min(row['xmin'], row['xmax']) + (map_w / 2)
                center_y = min(row['ymin'], row['ymax']) + (map_h / 2)
                
                row_idx, col_idx = src.index(center_x, center_y)
                
                # Apply box_scale to focus on crown interior
                p_w = max(2, int((map_w * box_scale) / src.res[0]))
                p_h = max(2, int((map_h * box_scale) / src.res[1]))
                
                win = Window(
                    col_off=col_idx - (p_w // 2),
                    row_off=row_idx - (p_h // 2),
                    width=p_w,
                    height=p_h
                )
                
                # Read RGB data (boundless=True prevents IndexError at edges)
                rgb = src.read([1, 2, 3], window=win, boundless=True, fill_value=0).astype(float)
                
                # --- CALCULATIONS ---
                R, G, B = rgb
                # VDVI Formula: (2*G - R - B) / (2*G + R + B)
                vdvi = (2 * G - R - B) / (2 * G + R + B + 1e-6)
                
                # Mask out nodata/background pixels
                data_mask = (R > 0) | (G > 0) | (B > 0)
                
                # Apply Adaptive Binary Threshold
                live_mask = (vdvi > adaptive_threshold) & data_mask
                
                # Calculate Fractional Canopy Cover
                total_pix = np.count_nonzero(data_mask)
                live_pix = np.sum(live_mask)
                
                fcc = live_pix / total_pix if total_pix > 0 else 0
                fcc_scores.append(round(fcc, 3))

            except Exception as e:
                print(f"Skipping index {idx} due to error: {e}")
                fcc_scores.append(np.nan)

    # 3. SAVE RESULTS
    df['fcc_score'] = fcc_scores
    save_path = output_csv if output_csv else csv
    df.to_csv(save_path, index=False)
    print(f"Successfully added adaptive FCC to {save_path}")
    return df

# User example:
# csv = "~/Desktop/Geospatial/Clean_Data/pc/pc_2019_final.csv"
# ortho = "~/Desktop/Geospatial/Tiles/Brownsville/Sep_2019_ref_3.tif"
# add_fcc_to_csv(csv, ortho, box_scale=0.6, percentile=70, thresh_factor=0.45)


def plot_tree_health_comparison(csv_path, rgb_path, num_samples=6, box_scale=0.6, percentile=70, thresh_factor=0.45):
    df = pd.read_csv(csv_path)
    valid_df = df.dropna(subset=['xmin', 'ymin', 'xmax', 'ymax']).copy()

    with rasterio.open(rgb_path) as src:
        # 1. TILE CALIBRATION
        print(f"Analyzing spectral baseline for {rgb_path.split('/')[-1]}...")
        healthy_ceiling = tile_spec_calibration(df, src, box_scale, percentile)
        adaptive_threshold = healthy_ceiling * thresh_factor
        
        # 2. SAMPLING
        samples = valid_df.sample(n=min(num_samples, len(valid_df)))
        
        # 5 Panels: RGB | VDVI Heatmap | Spectral Signature (Histogram) | Binary Mask | Score
        fig, axes = plt.subplots(len(samples), 5, figsize=(25, 5 * len(samples)))
        if len(samples) == 1: axes = np.expand_dims(axes, axis=0)

        for i, (idx, row) in enumerate(samples.iterrows()):
            try:
                # Pixel-aligned extraction logic
                map_w, map_h = abs(row['xmax']-row['xmin']), abs(row['ymax']-row['ymin'])
                center_x, center_y = min(row['xmin'], row['xmax'])+(map_w/2), min(row['ymin'], row['ymax'])+(map_h/2)
                row_idx, col_idx = src.index(center_x, center_y)
                
                p_w_f, p_h_f = max(2, int(map_w/src.res[0])), max(2, int(map_h/src.res[1]))
                p_w_s, p_h_s = max(2, int((map_w*box_scale)/src.res[0])), max(2, int((map_h*box_scale)/src.res[1]))
                
                win_f = Window(col_idx-(p_w_f//2), row_idx-(p_h_f//2), p_w_f, p_h_f)
                win_s = Window(col_idx-(p_w_s//2), row_idx-(p_h_s//2), p_w_s, p_h_s)
                
                rgb_f = src.read([1,2,3], window=win_f, boundless=True, fill_value=0)
                rgb_s = src.read([1,2,3], window=win_s, boundless=True, fill_value=0).astype(float)
                
                # --- CALCULATIONS ---
                R, G, B = rgb_s
                vdvi = (2*G - R - B) / (2*G + R + B + 1e-6)
                data_mask = (R > 0) | (G > 0) | (B > 0)
                vdvi_data = vdvi[data_mask]
                
                live_mask = (vdvi > adaptive_threshold) & data_mask
                score = np.sum(live_mask) / np.count_nonzero(data_mask) if np.any(data_mask) else 0

                # --- PANEL 1: CONTEXT ---
                axes[i, 0].imshow(np.clip(np.moveaxis(rgb_f, 0, -1)/255.0, 0, 1))
                rect = patches.Rectangle((win_s.col_off - win_f.col_off, win_s.row_off - win_f.row_off), 
                                         p_w_s, p_h_s, linewidth=2, edgecolor='yellow', fill=False, linestyle='--')
                axes[i, 0].add_patch(rect)
                axes[i, 0].set_title(f"Tree {idx}: Context")
                axes[i, 0].axis('off')

                # --- PANEL 2: VDVI HEATMAP ---
                im = axes[i, 1].imshow(vdvi, cmap='RdYlGn', vmin=-0.1, vmax=healthy_ceiling)
                axes[i, 1].set_title("VDVI Intensity")
                plt.colorbar(im, ax=axes[i, 1], fraction=0.046, pad=0.04)
                axes[i, 1].axis('off')

                # --- PANEL 3: SPECTRAL SIGNATURE (HISTOGRAM) ---
                axes[i, 2].hist(vdvi_data, bins=30, color='gray', alpha=0.7)
                axes[i, 2].axvline(healthy_ceiling, color='forestgreen', linestyle='-', linewidth=2, label='Tile Baseline')
                axes[i, 2].axvline(adaptive_threshold, color='red', linestyle='--', linewidth=2, label='Threshold')
                axes[i, 2].set_title("Spectral Signature")
                axes[i, 2].set_xlabel("VDVI Value")
                if i == 0: axes[i, 2].legend(fontsize='small')

                # --- PANEL 4: BINARY MASK ---
                axes[i, 3].imshow(live_mask, cmap='Greens')
                axes[i, 3].set_title(f"Live Pixels (>{adaptive_threshold:.2f})")
                axes[i, 3].axis('off')

                # --- PANEL 5: SCORE ---
                axes[i, 4].text(0.5, 0.5, f"FCC:\n{score:.3f}", fontsize=20, ha='center', va='center', fontweight='bold')
                color = 'honeydew' if score > 0.7 else 'mistyrose' if score < 0.3 else 'ivory'
                axes[i, 4].set_facecolor(color)
                axes[i, 4].set_title("Health Score")
                axes[i, 4].axis('off')

            except Exception as e:
                print(f"Error {idx}: {e}")

    plt.tight_layout()
    plt.savefig("fcc_spectral_signature_diagnostic.png", dpi=300)
    print("Spectral diagnostic saved.")


# csv = "~/Desktop/Geospatial/Clean_Data/pc/pc_2025_final.csv"
# ortho = "~/Desktop/Geospatial/Tiles/Brownsville/Brownsville_2025__final_ref.tif"
# # add_fcc_to_csv(csv, ortho, chm)
# plot_tree_health_comparison(csv, ortho)


def visualize_synthetic_ndvi(rgb_tile_path, output_path="health_overview.png", downsample_factor=1):
    """
    Generates a side-by-side comparison of a True Color RGB tile and its 
    Synthetic NDVI (Green Leaf Index) counterpart.
    
    Args:
        rgb_tile_path (str): Path to the .tif RGB orthomosaic.
        output_path (str): Save path for the resulting visualization.
        downsample_factor (int): Increase this (e.g., 10, 20) to handle larger tiles.
    """
    print(f"Reading tile: {rgb_tile_path}...")
    
    with rasterio.open(rgb_tile_path) as src:
        # 1. Rigorous Downsampling for Visualization
        # We calculate the new dimensions to ensure the plot remains responsive
        out_shape = (
            src.count,
            int(src.height // downsample_factor),
            int(src.width // downsample_factor)
        )
        
        # Read the RGB bands (1, 2, 3)
        data = src.read(
            out_shape=out_shape,
            resampling=Resampling.bilinear
        )
        
        # 2. Prepare RGB for display (Normalize to 0-1)
        rgb = np.moveaxis(data[0:3], 0, -1)
        if rgb.max() > 1:
            rgb = rgb / 255.0
        rgb = np.clip(rgb, 0, 1)
        
        # 3. Calculate GLI (Synthetic NDVI)
        # Formula: (2*G - R - B) / (2*G + R + B)
        # We use float64 for precision during the calculation
        R = data[0].astype(float)
        G = data[1].astype(float)
        B = data[2].astype(float)
        
        # Adding epsilon (1e-6) to avoid division by zero
        gli = (2 * G - R - B) / (2 * G + R + B + 1e-6)

        gli = ( (2*G) - R - B ) / ( (2 * G) + R + B ) # calculate the different Visible Difference Vegetation Index (VDVI) (Wang et al. 2015)
        
        # 4. Create the Visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10), dpi=150)
        
        # Panel 1: True Color
        ax1.imshow(rgb)
        ax1.set_title(f"True Color (RGB)\n{rgb_tile_path.split('/')[-1]}", fontsize=16)
        ax1.axis('off')
        
        # Panel 2: Synthetic NDVI (GLI)
        # Using the 'RdYlGn' (Red-Yellow-Green) colormap common in NDVI products
        # vmin/vmax -0.1 to 0.4 is the standard range for forest vigor
        im = ax2.imshow(gli, cmap='RdYlGn', vmin=-0.1, vmax=0.2)
        ax2.set_title("Synthetic NDVI (Green Leaf Index)", fontsize=16)
        ax2.axis('off')
        
        # Add a scientific colorbar
        cbar = fig.colorbar(im, ax=ax2, orientation='vertical', fraction=0.03, pad=0.04)
        cbar.set_label('Vigor Index (GLI)', rotation=270, labelpad=20, fontsize=12)
        
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches='tight')
        print(f"Spectral health overview saved to: {output_path}")

# Example usage:
# rgb_tile = "~/Desktop/Annotations-local/testingdata/Monie_2025_5.png"
# visualize_synthetic_ndvi(rgb_tile, downsample_factor=1)
