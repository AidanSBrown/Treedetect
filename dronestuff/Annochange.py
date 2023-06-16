from deepforest.utilities import shapefile_to_annotations
import shapely
<<<<<<< HEAD
import geopandas as gpd

#shapely.speedups.disable()
#/Users/aidanbrown/Desktop/newshp/Fixforreal
#/Users/aidanbrown/Desktop/newshp/Fixforreal/FixFix.shp

import rasterio

# Path to the shapefile and image
shapefile_path = 'annotations.shp'
image_path = 'image.tif'

# Read the shapefile
annotations = gpd.read_file(shapefile_path)

# Open the image
image = rasterio.open(image_path, mode='r+')

# Get the image's affine transformation
transform = image.transform

# Get the CRS of the shapefile
shapefile_crs = annotations.crs

# Reproject the shapefile to match the image's CRS
annotations_reproj = annotations.to_crs(shapefile_crs)

# Loop over the annotations and update the image's affine transformation
for index, row in annotations_reproj.iterrows():
    # Get the bounding box coordinates of the annotation
    xmin, ymin, xmax, ymax = row['geometry'].bounds

    # Update the affine transformation with the annotation's bounding box
    transform *= rasterio.Affine.translation(xmin, ymin) * rasterio.Affine.scale((xmax - xmin) / image.width, (ymax - ymin) / image.height)

# Update the image's affine transformation
image.transform = transform

# Close the image
image.close()

cc = shapefile_to_annotations(
    shapefile="/Users/aidanbrown/Desktop/SHXPLEASE/GAHHHH.shp", 
    rgb="/Users/aidanbrown/Desktop/DroneIMG/Annotation.JPG", 
    convert_to_boxes=True,  
    )

# df = df.astype(pd.Int64Dtype())

print(cc)
=======
import geopandas
import pandas as pd

shapely.speedups.disable()



df = shapefile_to_annotations(
    shapefile=("/Users/aidanbrown/Desktop/newshp"), 
    rgb="/Users/aidanbrown/Desktop/Annotation.JPG", 
    convert_to_boxes=True,  
    )
# df = df.astype(pd.Int64Dtype())

print(df)
>>>>>>> main
