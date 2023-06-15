from deepforest import main
from deepforest import get_data
import matplotlib.pyplot as plt
import torch, torch.utils, torch.utils.data
import multiprocessing
from PIL import Image 
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from PIL import Image
import deepforest
import numpy as np
#import rioxarray as rio
#torch.set_num_threads(8)
model = main.deepforest()
model.use_release()


multiprocessing.set_start_method('fork')

if __name__ == '__main__':
    from multiprocessing import freeze_support
    #multiprocessing.set_start_method('fork')
    multiprocessing.freeze_support()

#from multiprocessing import freeze_support
#multiprocessing.set_start_method('fork')
#multiprocessing.freeze_support()

#image_path = "/Users/aidanbrown/Desktop/DroneIMG/Small1.png"


#torch.set_num_threads = threadworkers
#dataset = image_path


#raster_path = get_data("OSBS_029.tif")
# Window size of 300px with an overlap of 25% among windows for this small tile.
#predicted_raster = model.predict_tile(raster_path, return_plot = True, patch_size=300,patch_overlap=0.25)


tile_path = '/Users/aidanbrown/Documents/dev/Treedetect/dronestuff/dronetest.JPG'


predicted_raster = model.predict_tile(tile_path, return_plot=True)
plt.imshow(predicted_raster)
plt.show()


model.predict_file


#csv_file = ("testfile_deepforest.csv")
#boxes = model.predict_file(csv_file=csv_file, root_dir = os.path.dirname(csv_file),savedir=".")



#def whatevenisthis():
  #  predicted_raster = model.predict_tile(tile_path, return_plot=True,patch_size=1000, patch_overlap=0.05)
    
