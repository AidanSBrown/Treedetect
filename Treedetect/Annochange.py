from deepforest import preprocess
from deepforest import utilities
import os
import csv
from PIL import Image



# df = utilities.shapefile_to_annotations(
#     shapefile="/Users/aidanbrown/Desktop/Annolog/Batch3QGIS/batch_3_6.shp", 
#     rgb="/Users/aidanbrown/Desktop/Annolog/Batch3imgs/Batch_3_6.png", convert_to_boxes=False, buffer_size=0.15
# )

# file_path = '/Users/aidanbrown/Desktop/Annolog/Batch3anno/batch_3_6.csv'

# df.to_csv(file_path,index=False)


# csvfile = ("/Users/aidanbrown/Desktop/Annolog/Batch3anno/batch_3_9.csv")
# image_path = ("/Users/aidanbrown/Desktop/Annolog/Batch3imgs/Batch_3_9.png")
# dir = ("/Users/aidanbrown/Desktop/Annolog/Batch3training")


# preprocess.split_raster(annotations_file=csvfile,
#                         path_to_raster=image_path,
#                         # numpy_image="",
#                         base_dir=dir,
#                         patch_size=500,
#                         patch_overlap=0.05,
#                         allow_empty=False)

                    