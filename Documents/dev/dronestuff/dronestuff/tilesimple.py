from deepforest import main
from deepforest import get_data
import os
import matplotlib.pyplot as plt
model = main.deepforest()
model.use_release()
import multiprocessing
import deepforest 
multiprocessing.set_start_method('fork')
import pytorch_lightning as torch
print(deepforest.__version__)

import torch

torch.set_num_threads(8)


if __name__ == '__main__':
   from multiprocessing import freeze_support
   #multiprocessing.set_start_method('fork')
   freeze_support()



raster_path = get_data("OSBS_029.tif")
# Window size of 300px with an overlap of 25% among windows for this small tile.
predicted_raster = model.predict_tile(raster_path, return_plot = True, patch_size=200,patch_overlap=0.25)

plt.show(predicted_raster)