from deepforest import main
import multiprocessing
import matplotlib.pyplot as plt
from matplotlib import pyplot
import numpy
import torch

## loading deepforest model
model = main.deepforest(config_file = "/Users/aidanbrown/Documents/dev/Treedetect/config/aidanconfig1.yml")
model.use_release()

## load self multiclass module
# model.model.load_state_dict(torch.load('models/updatedmultimodel.pth'))


# image_path = ("image-path")

#predict a single small image crop
# image = model.predict_image(path="image-relative-path",return_plot=True) #,return_plot=True
# plt.imshow(image[:,:,::-1])



tile_path = '/Users/aidanbrown/Desktop/Annolog/Batch2imgs/batch_2_7 copy.png'

## predict a larger tile, splits image and recombines
# predicted_raster = model.predict_tile(tile_path, return_plot=True, 
#                                       patch_size = 400, patch_overlap = 0.10, 
#                                       color = (255, 100, 50), thickness = int(3)
#                                      )

# plt.imshow(predicted_raster)
# plt.show()


## Loading multiclass model
dict_labels = {'Dead': 0, 'Alive': 1}

multi_class_m = main.deepforest(num_classes=2, label_dict=dict_labels, config_file = "/Users/aidanbrown/Documents/dev/Treedetect/config/aidanconfig1.yml")

multi_class_m.model.load_state_dict(torch.load('models/mostacc.pth'))


## predicting larger tile
# predicted_raster = multi_class_m.predict_tile(tile_path, return_plot=False, 
#                                       patch_size = 500, patch_overlap = 0.10, 
#                                       color = (255, 100, 50), thickness = int(3)
#                                      )

# print(predicted_raster)
# plt.imshow(predicted_raster)
# plt.show()



## predicting a set of images in a csv file
# csv_file = ("dronestuff/Data/randomcsv.csv")
# boxes = model.predict_file(csv_file=csv_file, root_dir = '/Users/aidanbrown/Documents/dev/TreeDetect',savedir=".")

# ##way to combine these into one usable function??

def predicting(tile = None, 
            image = None, 
            file = None,
            string = None, 
            return_plot = False):
    """
    Combining the functionality of three deepforest predict functions for easier access

    tile: specify if using a tile (recomended for over 40^2 meters large area)
    image: specify if using a smaller image (specify how to tell)
    file: specify if using a file pointing to images
    string: Path to your object

    
    ##can this be where I solve the pixel density issue??
    """
   
    ##pix density some way to solve?


    if tile:
        predicted_raster = multi_class_m.predict_tile(image=string, return_plot=return_plot, 
                                      patch_size = 500, patch_overlap = 0.10, 
                                      color = (255, 100, 50), thickness = int(3)
                                     )
        # plt.imshow(predicted_raster)
        plt.show()
        return predicted_raster
        
    if image:
        image = model.predict_image(string,return_plot=return_plot) 
        plt.imshow(image[:,:,::-1])
        plt.show()

    if file:
        boxes = model.predict_file(csv_file=string, root_dir = '/Users/aidanbrown/Documents/dev/TreeDetect',savedir=".")
        return boxes
    
    if tile is None and image is None and file is None:
        ImportError("must have an input")


predicting("/Users/aidanbrown/Documents/dev/Treedetect/data/Small1.jpg")


