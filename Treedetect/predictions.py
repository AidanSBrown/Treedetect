from deepforest import main
import multiprocessing
import os
import matplotlib.pyplot as plt
from matplotlib import pyplot
import numpy
import torch


model = main.deepforest(config_file = "/Users/aidanbrown/Documents/dev/Treedetect/config/aidanconfig1.yml")
model.use_release()
model = torch.load('models/updatedmultimodel.pth')
model.model.load_state_dict(torch.load('models/updatedmultimodel.pth'))


# image = model.predict_image(path="image-relative-path",return_plot=True) #,return_plot=True
# plt.imshow(image[:,:,::-1])

# image_path = ("image-relative-path")
# boxes = model.predict_image(path = image_path)
# print (boxes)

# plot = model.predict_image(path = image_path, return_plot = True)##was false
# plot1 = numpy.array(plot)
# print (plot1)

# pyplot.imshow(plot1[:,:,::-1])
# pyplot.show()

#if __name__ == '__main__':
    #from multiprocessing import freeze_support
    #multiprocessing.set_start_method('fork')
    #freeze_support()


tile_path = '/Users/aidanbrown/Desktop/Geotest.JPG'


predicted_raster = model.predict_tile(tile_path, return_plot=True, 
                                      patch_size = 400, patch_overlap = 0.10, 
                                      color = (255, 100, 50), thickness = int(3)
                                     )

plt.imshow(predicted_raster)
plt.show()



# if __name__ == '__main__':
#     from multiprocessing import freeze_support
#     #multiprocessing.set_start_method('fork')
#     multiprocessing.freeze_support()


# csv_file = ("dronestuff/Data/randomcsv.csv")
# boxes = model.predict_file(csv_file=csv_file, root_dir = '/Users/aidanbrown/Documents/dev/TreeDetect',savedir=".")

# ##way to combine these into one usable function??


