from deepforest import main
from deepforest import get_data
import os
import matplotlib.pyplot as plt
from matplotlib import pyplot
model = main.deepforest()
model.use_release()
import deepforest


from PIL import Image
import numpy

image = model.predict_image(path="/Users/aidanbrown/Documents/dev/dronestuff/dronestuff/dronesmall.jpg",return_plot=True) #,return_plot=True
plt.imshow(image[:,:,::-1])

image_path = ("/Users/aidanbrown/Documents/dev/dronestuff/dronestuff/dronesmall.jpg")
boxes = model.predict_image(path = image_path)
print (boxes)

plot = model.predict_image(path = image_path, return_plot = True)##was false
plot1 = numpy.array(plot)
print (plot1)

pyplot.imshow(plot1[:,:,::-1])
pyplot.show()














#plt.show(boxes)
#output_annotations = deepforest.preprocess.split_raster(
    #path_to_raster = ("/Users/aidanbrown/Documents/dev/dronestuff/dronestuff/dronetest.JPG"),
    #annotations_file = ("/Users/aidanbrown/Desktop"),
    #base_dir = ("/Users/aidanbrown/Desktop"),
    #patch_size = 100
    
#)

#output_annotations.to_csv("new_annotations.csv")

#results = model.evaluate(
   ## csv_file="new_annotations.csv",
  ##  root_dir= base_dir
#)

##belive this isn't showing because it is a tile, which is much larger
##the JPG yielded more boxes but still not nearly as many as the png tile
##also seems to be low predictive score don't know if this means there is just little overlap or if its not sure if its a tree