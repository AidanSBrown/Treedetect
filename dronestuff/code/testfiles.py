from deepforest import main, utilities, get_data
import rasterio
import pandas as pd
from PIL import Image
import numpy as np
from matplotlib import pyplot
#from IPython.display import display

m = main.deepforest()
m.use_release(check_release=False)

img = ("dronestuff/Data/georeftest/Geotest2.tif")
output_file = "dronestuff/Data/georeftest/output.jpg"

r = rasterio.open(img)
transform = r.transform 
crs = r.crs
print(crs)


df = m.predict_image(path=img)
gdf = utilities.boxes_to_shapefile(df, root_dir = '/Users/aidanbrown/Documents/dev/TreeDetect/dronestuff/Data/georeftest', 
                                   projected=True, flip_y_axis=True)

print (gdf.total_bounds)
print (gdf.crs)
#gdf.to_csv('geo.csv')

df = m.predict_tile(output_file, return_plot=False, 
                                      patch_size = 600, patch_overlap = 0.25, 
                                      color = (255, 100, 50), thickness = int(3)
                                    )

df.to_csv('geo.csv')

