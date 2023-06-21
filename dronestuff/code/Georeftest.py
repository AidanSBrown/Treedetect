from deepforest import main, utilities, get_data
import rasterio
import pandas as pd
from PIL import Image
import numpy as np
from matplotlib import pyplot
#from IPython.display import display

m = main.deepforest()
m.use_release(check_release=False)


#img = "dronestuff/Data/georeftest/Geotest2.tif"
#root_dir = '/Users/aidanbrown/Documents/dev/TreeDetect/dronestuff/Data/georeftest'

image = "Geotest2.tif"
img = "dronestuff/Data/georeftest/Geotest2.tif"
root_dir1 = '/Users/aidanbrown/Documents/dev/TreeDetect/dronestuff/Data/georeftest'
root_dir2 = '/Users/aidanbrown/Documents/dev/TreeDetect/dronestuff/Data'
root_dir3 = '/Users/aidanbrown/Documents/dev/TreeDetect/dronestuff/Data/georeftest'
output_file = "dronestuff/Data/output.jpg"

r = rasterio.open(img)
#crs = 32618
transform = r.transform 


df = m.predict_tile(output_file, return_plot=False, 
                                      patch_size = 600, patch_overlap = 0.25, 
                                      color = (255, 100, 50), thickness = int(3)
                                     )



gdf = utilities.boxes_to_shapefile(df, root_dir2, projected=True, flip_y_axis=False)

print (gdf.total_bounds)
print (gdf.crs)


def convert_geotiff_to_jpeg(input_file, output_file):
    # Open the GeoTIFF file
    geotiff_image = Image.open(input_file).convert("RGB")

    # Convert to JPEG
    geotiff_image.convert("RGB").save(output_file, "JPEG")

##when working with new images, the output image will not be saved to the data section,
#but rather treedetect as a whole, best to figure that out for future

input_file = "dronestuff/Data/georeftest/Geotest2.tif"
output_file = "dronestuff/Data/output.jpg"
#convert_geotiff_to_jpeg(input_file, output_file)


#df = np.reshape(df, (5000, 1624*3))  # Assuming the last dimension represents RGB channels (3 channels)
#df = pd.DataFrame(df, columns=['dronestuff/Data/output.jpg', 5000, 4872])  # Replace '...' with other column names if available

gdf = utilities.boxes_to_shapefile(gdf, root_dir2, projected=True, flip_y_axis=False)

print(gdf)

gdf.to_csv('geo.csv')


##  tile prediction -> image -> gdf function and everything