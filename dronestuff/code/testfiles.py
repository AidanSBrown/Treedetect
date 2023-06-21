from deepforest import main, utilities, get_data
import rasterio
import pandas as pd
from PIL import Image
import numpy as np
from matplotlib import pyplot
#from IPython.display import display

m = main.deepforest()
m.use_release(check_release=False)

img = get_data("OSBS_029.tif")
r = rasterio.open(img)
transform = r.transform 
crs = r.crs
print(crs)


df = m.predict_image(path=img)
gdf = utilities.boxes_to_shapefile(df, projected=True, flip_y_axis=True)


