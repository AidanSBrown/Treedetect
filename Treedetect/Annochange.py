from deepforest import preprocess
from deepforest import utilities
import os
import csv
from PIL import Image



df = utilities.shapefile_to_annotations(
    shapefile="/Users/aidanbrown/Desktop/Annolog/Potential_testing_images/Val_dense.shp", 
    rgb="/Users/aidanbrown/Desktop/Annolog/Potential_testing_images/Val_Dense.png", convert_to_boxes=False, buffer_size=0.15
)







file_path = '/Users/aidanbrown/Desktop/Annolog/Potential_testing_images/val_dense'

df.to_csv(file_path,index=False)


# csvfile = ("/Users/aidanbrown/Desktop/Annolog/Set4anno/set_4_4.csv")
# image_path = ("/Users/aidanbrown/Desktop/Annolog/Set4imgs/set_4_4.png")
# dir = ("/Users/aidanbrown/Desktop/Annolog/Set4training")


# preprocess.split_raster(annotations_file=csvfile,
#                         path_to_raster=image_path,
#                         # numpy_image="",
#                         base_dir=dir,
#                         patch_size=500,
#                         patch_overlap=0.05,
#                         allow_empty=False)

                    