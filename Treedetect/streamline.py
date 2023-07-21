import deepforest 
import pandas as pd
import rasterio as rio
import numpy as np




class InputImage():

    def __init__(self,
                 df=None,
                 shapefile=None,
                 csv_file=None,
                 shp_path=None):
        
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

    raise SyntaxError
    ValueError
    TypeError
        
    



class SlicedImageSet():
    #one pointing to many
    def __init__(self) -> None:
        pass