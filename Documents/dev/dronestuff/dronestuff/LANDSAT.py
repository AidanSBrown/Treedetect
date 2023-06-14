import os
from glob import glob
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import geopandas as gpd
import xarray as xr
import rioxarray as rxr
import earthpy as et
import earthpy.spatial as es
import earthpy.plot as ep
import rasterio

landsat_path = os.path.join(os.path.expanduser("~"),"Desktop", "Landsat08image.tif")

test_path = "/Users/aidanbrown/Desktop/Landsat08image.tif"


landsat = rxr.open_rasterio(test_path) if os.path.exists else print ("DNE")


landsat_dir = os.path.join(os.path.expanduser("~"),"Documents", "Landsat08image.tif")


#band_paths = (os.path.expanduser("~"),"Desktop/Landsat08image.tif") ####
band_paths = os.path.expanduser("~") + "/Desktop/Landsat08image.tif"



landsat = rxr.open_rasterio(landsat_path) if os.path.exists else print ("DNE")



image_file = landsat_path




os.path.exists(landsat_dir)

bandlist = rxr.open_rasterio(band_paths, masked=True)
landsat_bands = xr.concat((bandlist), dim="band")

##landsat_bands = (bandlist)

band_1 = landsat_bands
band_1.shape
print(band_1.shape)

band_1_squeezed = np.squeeze(band_1.sel(band = 1))
band_1_squeezed.shape
print (band_1_squeezed.shape)


#rxr.open_rasterio(band1.something), masked=True)
##.sel(band = 1)
##band_1_squeezed = np.squeeze(band_1.shape)
#print (band_1_squeezed.shape)


## Plotting data

f, ax=plt.subplots()
band_1_squeezed.plot.imshow(ax=ax,
                  cmap="Greys_r")
ax.set_axis_off()
ax.set_title("Plot of Band 1")
#plt.show()

#def open_clean_bands(band_paths):
   # all_bands = []
    #for i in enumerate(band_paths):
       # all_bands.append(open_clean_bands(aband))
       # all_bands[i]['band'] = i + 1


   # return rxr.open_rasterio(band_paths, masked=True).squeeze()

##plotting color image
ep.plot_rgb(band_1.values,
            rgb=[1, 0, 2,],
            title="hope this works",
            #stretch = True,
            #str_clip = 1
            )

##plt.show()

##histogram of values 
band_titles = ["Green", 
               "Blue", 
               "Red", 
               ]

ep.hist(band_1.values,
        title=band_titles)

plt.show()

new = np.isnan(band_1)

np.all(new)