import deepforest 
import pandas as pd
import rasterio as rio
import numpy as np
from deepforest import main
import torch
import matplotlib.pyplot as plt
from PIL import Image


class Inputtraining():

    def __init__(self,
                 df=None,
                 shapefile_path=None,
                 image=None,
                 image_path=None):
        
     """
        #take an array or None and pd df or None ...
        (everything or none optional)
        innit should be able to take all/none and check that it has at least one of each otherwise 
        #then if path create in-memory versions of both immediately

        memory representation of image when reading in (numpy array)
        All the information in the shapefile as a pandas df
        optional path to image on disk
        optional path to shapefile  
        
        learn to throw errors and throw error if input is not right 
        also throw at a csv reading if reason


        could add something to address pixel density
        
        Addressing pixel density would be a major win/contribution to the extension,
        as it is a touchy thing that would be wonderful to automate
     """

     if df is None and shapefile_path is None:
            raise ImportError("Needs either pandas dataframe or shapefile path")


     if image is None and image_path is None:
            raise ImportError("Needs either image as numpy array or image path")

     if shapefile_path:
            self.df = pd.read_csv(shapefile_path)
            print("Reading shapefile from disk")
        ######## convert to pandas df
     else:
            self.dataframe = df
            print("using dataframe provided")

     if image_path:
            self.image = Image.open(image)
            print("Reading image from disk...")

     else:
          self.image = image
          print("Using numpy image provided")

# Inputtraining()








class SlicedtrainingSet():
    #one pointing to many
    def __init__(self) -> None:
        pass


class MortalityModel():
    def __init__(self,
                 num_classes=2,
                 label_dict={'Dead': 0, 'Alive': 1},
                 config_file='config/aidanconfig1.yml'):
        self.model = main.deepforest(num_classes=len(label_dict), label_dict=label_dict, config_file=config_file)
        self.model.model.load_state_dict(torch.load('models/newmulti.pth copy'))


    ##use multi vs use single??? (would change mortality model)
    ## also see df docs "extending the df module" for another way to init own class
        
    def predict(self,
                tile = None, 
                image = None, 
                file = None, 
                return_plot = False):
        """
        Combining the functionality of three deepforest predict functions for easier access, potentially in comand line

        tile: path to larger tile image 
        image: path to smaller image (specify how to tell
        file: path to file of images for prediction
        
        ##can this be where I solve the pixel density issue??
        """
    
        ##pix density some way to solve?


        if tile:
            predicted_raster = self.model.predict_tile(tile, return_plot=return_plot, 
                                        patch_size = 500, patch_overlap = 0.10, 
                                        color = (255, 100, 50), thickness = int(3)
                                        )
            plt.imshow(predicted_raster)
            plt.show()
            return predicted_raster
            
        if image:
            image = self.model.predict_image(path=image,return_plot=return_plot) 
            plt.imshow(image[:,:,::-1])
            plt.show()

        if file:
            boxes = self.model.predict_file(csv_file=file, root_dir = '/Users/aidanbrown/Documents/dev/TreeDetect',savedir=".")
            return boxes
        
        if tile is None and image is None and file is None:
            raise ValueError("must have an input")
            # is this actucally going to raise error?



# MortalityModel()
# model.predict(tile='/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1_0.png')



