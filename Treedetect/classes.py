import deepforest 
import pandas as pd
import rasterio as rio
import numpy as np
from deepforest import main
import torch
import matplotlib.pyplot as plt
from PIL import Image
import geopandas as gpd
from deepforest import utilities


class Inputtraining():

    def __init__(self,
                 df=None,
                 shapefile_path=None,
                 image=None,
                 image_path=None):
        
     """
        Function to streamline model training workflow, this function allows you to input paths to your files or in-memory versions of what you want to convert for training
        
        Takes one image and its hand-annotations and converts them for training, please keep the image and annotation file in the same folder for best preformance

        Args:
            df: A dataframe of annotations
            shapefile_path: Path to a shapefile of image annotations
            image: Image to read which is a numpy/array
            image_path: Path to image 
        
        Returns:
            A .pth file model trained on input data

        
    
     """
     
     if df is None and shapefile_path is None:
            raise ImportError("Needs either pandas dataframe or shapefile path")


     if image is None and image_path is None:
            raise ImportError("Needs either image as numpy array or image path")

     if shapefile_path:   
          self.df = utilities.shapefile_to_annotations(
                    shapefile="/Users/aidanbrown/Desktop/Annolog/Potential_testing_images/Val_dense.shp", 
                    rgb="/Users/aidanbrown/Desktop/Annolog/Potential_testing_images/Val_Dense.png", convert_to_boxes=False, buffer_size=0.15
                     )  
          print("Reading shapefile from disk")
        ######## convert to pandas df
     else:
        self.dataframe = df
        print("using dataframe provided")

     if image_path:
            self.image = Image.open(image_path)
            print("Reading image from disk...")

     else:
          self.image = image
          print("Using numpy image provided")


    def test(self):
       print (self.df)

    ##what next - 
       #have the csv as a df,
       #option to save as df
       #split image into chunks and do that whole split process, keep it all saved in memory 
       #train the model on it
       #need to make this accessable to other's config files, currently just using own

        
    # preprocess.split_raster(annotations_file=csvfile,
    #                         path_to_raster=image_path,
    #                         # numpy_image="",
    #                         base_dir=dir,
    #                         patch_size=500,
    #                         patch_overlap=0.05,
    #                         allow_empty=False)

       



    
instance = Inputtraining(shapefile_path="/Users/aidanbrown/Desktop/Annolog/Batch3QGIS/batch_3_8.shp",
              image_path="/Users/aidanbrown/Desktop/Annolog/Batch3imgs/Batch_3_8.png")

instance.test()






# class MortalityModel():
#     def __init__(self,
#                  num_classes=2,
#                  label_dict={'Dead': 0, 'Alive': 1},
#                  config_file='config/aidanconfig1.yml'):
#         self.model = main.deepforest(num_classes=len(label_dict), label_dict=label_dict, config_file=config_file)
#         self.model.model.load_state_dict(torch.load('models/newmulti.pth copy'))


#     ##use multi vs use single??? (would change mortality model)
#     ## also see df docs "extending the df module" for another way to init own class
        