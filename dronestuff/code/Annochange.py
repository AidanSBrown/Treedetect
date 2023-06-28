from deepforest import main, preprocess
from deepforest.visualize import plot_predictions
from deepforest.utilities import shapefile_to_annotations
import csv
import rasterio as rio
import geopandas as gpd
from glob import glob
import os
import matplotlib.pyplot as plt
import numpy as np
from shapely import geometry


df = shapefile_to_annotations(
    shapefile="/Users/aidanbrown/Desktop/Annolog/SHP/mixanno2.shp", 
    rgb="/Users/aidanbrown/Desktop/Annolog/img/mixanno1b.png", convert_to_boxes=True, savedir="."
)

# # print(df)
# df.to_csv("highanno.csv",index=False)
# annotations = preprocess.split_raster(
#     path_to_raster='/Users/aidanbrown/Desktop/Secondtry.png',
#     annotations_file="highanno.csv",
#     patch_size=440,
#     patch_overlap=0,
#     base_dir='dronestuff/Data/zz',
#     allow_empty=False
# )
print(df)
num_annotations = len(df)
print("Number of annotations:", num_annotations)
# # Calculate the window ymin value
# window_ymin = 0  # Replace with your actual window ymin value

# # Update the selected slice of the DataFrame using .loc accessor
# df.loc[:, 'ymin'] = df.ymin - window_ymin

# # Specify the file path and name for the CSV file
# csv_file_path = "dronestuff/Data/highannodata.csv"


df.to_csv('/Users/aidanbrown/Desktop/Annolog/csv/mix1b.csv', index=False)


