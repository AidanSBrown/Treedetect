import deepforest 
import pandas as pd
import rasterio as rio
import numpy as np




class InputImage():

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

        # if df is None and shapefile_path is None:
        #     ImportError("Needs either pandas dataframe or shapefile path")


        # if image is None and image_path is None:
        #     ImportError("Needs either image as numpy array or image path")

        # if shapefile_path:
        #     print("hello")
        # ######## convert to pandas df
        # else:
        #     dataframe = df

        





     



    

       
        
    



class SlicedImageSet():
    #one pointing to many
    def __init__(self) -> None:
        pass