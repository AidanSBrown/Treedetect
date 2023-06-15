from deepforest import main
from deepforest import get_data
import os
import matplotlib.pyplot as plt
from torch import multiprocessing
model = main.deepforest()
model.use_release()



#multiprocessing.set_start_method('fork')

if __name__ == '__main__':
    from multiprocessing import freeze_support
    #multiprocessing.set_start_method('fork')
    multiprocessing.freeze_support()


csv_file = ("/Users/aidanbrown/Documents/dev/dronestuff/dronestuff/Hopeplease.csv")
boxes = model.predict_file(csv_file=csv_file, root_dir = '/Users/aidanbrown/Documents/dev/dronestuff',savedir=".")

#/Users/aidanbrown/Desktop/DroneIMG/
#/Users/aidanbrown/Desktop/DroneIMG/Annotation.JPG
