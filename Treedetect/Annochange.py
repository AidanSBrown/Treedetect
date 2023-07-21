from deepforest import preprocess
from deepforest import utilities
import pandas as pd
import cv2
import tempfile
import rasterio
import csv
from PIL import Image
import os
import csv
from PIL import Image


csvfile = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2box.csv")
image_path = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2.JPG")
overlap = 0.10  # No overlap between tiles
dir = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv")






# df = utilities.shapefile_to_annotations(
#     shapefile="/Users/aidanbrown/Desktop/Annolog/Batch2QGIS/Batch_2_7_newlive.shp", 
#     rgb="/Users/aidanbrown/Desktop/Annolog/Batch2imgs/Batch_2_7.png", convert_to_boxes=False, buffer_size=0.15
# )

# file_path = '/Users/aidanbrown/Desktop/Annolog/Batch2anno/batch_2_8.csv'

# df.to_csv(file_path,index=False)




# csvfile = ("/Users/aidanbrown/Desktop/Annolog/Batch2anno/batch_2_7.csv")
# image_path = ("/Users/aidanbrown/Desktop/Annolog/Batch2imgs/Batch_2_7.png")
# overlap = 0.10 
# dir = ("/Users/aidanbrown/Desktop/Annolog/Batch2training")


preprocess.split_raster(annotations_file=csvfile,
                        path_to_raster=image_path,
                        # numpy_image="",
                        base_dir=dir,
                        patch_size=500,
                        patch_overlap=0.10,
                        allow_empty=False)

                    