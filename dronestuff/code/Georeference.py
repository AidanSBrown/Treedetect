from deepforest import main, utilities, get_data
import rasterio
import geopandas as gpd

m = main.deepforest()
m.use_release(check_release=False)



# Load the image as a GeoDataFrame
gdf = gpd.read_file('dronestuff/Data/Annotation.JPG')

# Assign the CRS
gdf.crs = 'EPSG:4326'  # Example: Assigning WGS84 CRS



img = "dronestuff/Data/Annotation.JPG"
r = rasterio.open(img)
transform = r.transform 
crs = r.crs
print(crs)

img = "dronestuff/Data/Annotation.JPG"
tile_path = "dronestuff/Data/Annotation.JPG"

#df = m.predict_tile(tile_path, return_plot=True, 
                                      #patch_size = 500, patch_overlap = 0.25, 
                                      #color = (255, 100, 50), thickness = int(3)
                                     #)
#gdf = utilities.boxes_to_shapefile(df, root_dir = "dronestuff/Data", projected=True, flip_y_axis=False)

#df = m.ppredict_image(img)
####f = m.predict_image(path=img)
#gdf = utilities.annotations_to_shapefile(df, transform=transform, crs=crs)