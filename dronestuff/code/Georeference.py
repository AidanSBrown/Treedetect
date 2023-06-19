from deepforest import main, utilities, get_data
import rasterio
import geopandas as gpd

m = main.deepforest()
m.use_release(check_release=False)


#from osgeo import gdal, osr

#def update_gcp(df, fname):
   # """Update the file with GCPs stored in dataframe"""

    # Open file in update mode
  #  ds = gdal.Open(fname, gdal.GA_Update)
    # Set spatial reference for the file (if not there)
  #  sr = osr.SpatialReference()
 #   sr.ImportFromEPSG(XXXX) #XXX is the projection of your points

    # Now, let's say you have your ground control points in a pandas
    # dataframe. Basically:
    # 1. Map coordinates easting
    # 2. Map coordinates northing
    # 3. Map elevation
    # 4. Column
    # 5. Row

 #   gcps = [gdal.GCP(df.x_map, df.y_map, df.z, df.i_pix, df.j_pix),
      #      for j, row in df.iterrows()]

    # The following bit updates the dataset with the GCPs and projection
    # information
  #  ds.SetGCPs(gcps, sr.ExportToWkt())

    # Remember to close the file
   # ds = None








# Load the image as a GeoDataFrame
#gdf = gpd.read_file('dronestuff/Data/georeftest/Geotest.JPG')


img = "dronestuff/Data/georeftest/Geotest2.tif"
root_dir = '/Users/aidanbrown/Documents/dev/TreeDetect/dronestuff/Data/georeftest'
r = rasterio.open(img)
#crs = 32618
transform = r.transform 


df = m.predict_image(path=img)
gdf = utilities.boxes_to_shapefile(df, root_dir, projected=True, flip_y_axis=False)

#print (gdf.total_bounds)
print (gdf.crs)




crs = 32618   #(Seems to be band on eastern shore delmarva)
#426270.63,4146522.23

#img = ""
#tile_path = "dronestuff/Data/Annotation.JPG"

#df = m.predict_tile(tile_path, return_plot=True, 
                                      #patch_size = 500, patch_overlap = 0.25, 
                                      #color = (255, 100, 50), thickness = int(3)
                                     #)
#gdf = utilities.boxes_to_shapefile(df, root_dir = "dronestuff/Data", projected=True, flip_y_axis=False)

#df = m.ppredict_image(img)
####f = m.predict_image(path=img)
#gdf = utilities.annotations_to_shapefile(df, transform=transform, crs=crs)