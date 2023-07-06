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


test_path = "/Users/aidanbrown/Desktop/dronepic.png"

test_path2 = os.path.expanduser("~") + "/Desktop/dronepic.png"

