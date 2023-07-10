from deepforest import main
from deepforest import get_data
import matplotlib.pyplot as plt
import multiprocessing

model = main.deepforest()
model.use_release()
model.config["workers"] = 0
multiprocessing.set_start_method('fork')

#if __name__ == '__main__':
    #from multiprocessing import freeze_support
    #multiprocessing.set_start_method('fork')
    #freeze_support()


tile_path = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno2largenoalpha.png'


predicted_raster = model.predict_tile(tile_path, return_plot=True, 
                                      patch_size = 400, patch_overlap = 0.10, 
                                      color = (255, 100, 50), thickness = int(3)
                                     )
plt.imshow(predicted_raster)
plt.show()

##500-600 patch size with path ovelap of 0.25 seems to preform decent for dronetest.jpg,
#  a 4000x3000 pixel, 5.3 mb image 
