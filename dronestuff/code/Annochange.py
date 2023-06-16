from deepforest.utilities import shapefile_to_annotations
import shapely
import geopandas as gpd
import rasterio

#shapely.speedups.disable()
#/Users/aidanbrown/Desktop/newshp/Fixforreal
#/Users/aidanbrown/Desktop/newshp/Fixforreal/FixFix.shp

#shapefile_path = 'dronestuff/Data/AnnotestA.shp'

# Read the shapefile
#gdf = gpd.read_file(shapefile_path)

# Clean the geometry by buffering and then applying the buffer operation in reverse
#gdf["geometry"] = gdf.geometry.buffer(0).buffer(0)

# Save the cleaned shapefile
#cleaned_shapefile_path = 'cleaned_annotations.shp'
#gdf.to_file(cleaned_shapefile_path)

df = shapefile_to_annotations(
    shapefile="dronestuff/Data/Hopeshp.shp", 
    rgb="dronestuff/Data/smallanno4.png", convert_to_boxes=True, buffer_size=500
)

df.to_csv("full_annotations.csv",index=False)
annotations = preprocess.split_raster(
    path_to_raster=image_path,
    annotations_file="full_annotations.csv",
    patch_size=450,
    patch_overlap=0,
    base_dir=".",
    allow_empty=False
)

print(df)