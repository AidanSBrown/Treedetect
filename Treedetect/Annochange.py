from deepforest import preprocess
from deepforest import utilities
import os
import csv
from PIL import Image



# df = utilities.shapefile_to_annotations(
#     shapefile="/Users/aidanbrown/Desktop/Annolog/Batch2QGIS/Batch_2_8.shp", 
#     rgb="/Users/aidanbrown/Desktop/Annolog/Batch2imgs/Batch_2_8.png", convert_to_boxes=False, buffer_size=0.15
# )

# file_path = '/Users/aidanbrown/Desktop/Annolog/Batch2anno/batch_2_8.csv'

# df.to_csv(file_path,index=False)


# csvfile = ("/Users/aidanbrown/Desktop/Annolog/Batch2anno/batch_2_8.csv")
# image_path = ("/Users/aidanbrown/Desktop/Annolog/Batch2imgs/Batch_2_8.png")
# dir = ("/Users/aidanbrown/Desktop/Annolog/Batch2training")


# preprocess.split_raster(annotations_file=csvfile,
#                         path_to_raster=image_path,
#                         # numpy_image="",
#                         base_dir=dir,
#                         patch_size=500,
#                         patch_overlap=0.10,
#                         allow_empty=False)

                    