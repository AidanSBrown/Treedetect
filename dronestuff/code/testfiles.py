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


df = m.predict_tile(output_file, return_plot=True, 
                                      patch_size = 600, patch_overlap = 0.25, 
                                      color = (255, 100, 50), thickness = int(3)
                                     )

pyplot.imshow(df)
pyplot.show()