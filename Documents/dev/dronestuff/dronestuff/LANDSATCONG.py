## conglomerate all landsat bands and calculate NDVI (In Landsat 8-9, NDVI = (Band 5 – Band 4) / (Band 5 + Band 4)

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
import rasterio as rio
import numpy



path1 = "/Users/aidanbrown/Downloads/LC09_L2SP_014034_20230418_20230420_02_T1/LC09_L2SP_014034_20230418_20230420_02_T1_SR_B1.TIF"
path2 = "/Users/aidanbrown/Downloads/LC09_L2SP_014034_20230418_20230420_02_T1/LC09_L2SP_014034_20230418_20230420_02_T1_SR_B2.TIF"
path3 = "/Users/aidanbrown/Downloads/LC09_L2SP_014034_20230418_20230420_02_T1/LC09_L2SP_014034_20230418_20230420_02_T1_SR_B3.TIF"
path4 = "/Users/aidanbrown/Downloads/LC09_L2SP_014034_20230418_20230420_02_T1/LC09_L2SP_014034_20230418_20230420_02_T1_SR_B4.TIF"
path5 = "/Users/aidanbrown/Downloads/LC09_L2SP_014034_20230418_20230420_02_T1/LC09_L2SP_014034_20230418_20230420_02_T1_SR_B5.TIF"

band1 = rxr.open_rasterio(path1)
band2 = rxr.open_rasterio(path2)
band3 = rxr.open_rasterio(path3)
band4 = rxr.open_rasterio(path4)
band5 = rxr.open_rasterio(path5)

#will be useful to make this a general code for opening anything and doing this 
# process instead of having to declare independent variables


paths = [path1, path2, path3, path4, path5]
bands = [band1, band2, band3, band4, band5]

#composite = band1 + band2 + band3 + band4 + band5

newpath = os.path.join(path1, path2, path3, path4, path5)

bandlist = rxr.open_rasterio(bands)
landsat_bands = xr.concat((bandlist), dim="band")

print(newpath)

landsat_bands.sort
landsat_bands.shape
#print(landsat_bands.shape)


band_squeezed = np.squeeze(band_1.sel(band = 1))
band_squeezed.shape
#print (band_squeezed.shape)

ep.plot_rgb(newpath.values,
            rgb=[0, 1, 2, 3, 4],
            title="hope this works",
            #stretch = True,
            #str_clip = 1
            )






#landsat = rxr.open_rasterio(path1)

#band_1 = rxr.open_rasterio(landsat, masked=True)
#band_1.shape

#band_2 = rxr.open_rasterio(landsat, masked=True)
#band_1.shape


##with rasterio.open(image_file) as src:
   # band_red = src.read(3)

#with rasterio.open(image_file) as src:
    #band_nir = src.read(4)