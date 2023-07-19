from deepforest import main
import os
import torch
import matplotlib.pyplot as plt
import numpy as np
import time
import pandas as pd
from PIL import Image



dict_labels = {'Dead': 0, 'Alive': 1}

csv_file = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/midanno2.csv")
val_file = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/waytoomanypix/denseanno1boxes.csv")

multi_class_m = main.deepforest(num_classes=len(dict_labels), label_dict=dict_labels)
deepforest_release_model = main.deepforest()
deepforest_release_model.use_release()
multi_class_m.model.backbone.load_state_dict(deepforest_release_model.model.backbone.state_dict())
multi_class_m.model.head.regression_head.load_state_dict(deepforest_release_model.model.head.regression_head.state_dict())


multi_class_m.config["train"]["csv_file"] = (csv_file)
multi_class_m.config["train"]["root_dir"] = os.path.dirname((csv_file))
multi_class_m.config["train"]["fast_dev_run"] = False
multi_class_m.config["batch_size"] = 8
multi_class_m.config["train"]['epochs'] = 10
multi_class_m.config["workers"] = 0


multi_class_m.config["validation"]["csv_file"] = val_file
multi_class_m.config["validation"]["root_dir"] = os.path.dirname(val_file)
multi_class_m.config["validation"]["val_accuracy_interval"] = 1


# multi_class_m.model.load_state_dict(torch.load('dronestuff/updatedmultimodel.pth'))


# multi_class_m.create_trainer(log_every_n_steps=1)
# start_time = time.time()
# multi_class_m.trainer.fit(multi_class_m)
# assert multi_class_m.num_classes == len(dict_labels)

# print(f"--- Training on CPU: {(time.time() - start_time):.2f} seconds ---")

# torch.save(multi_class_m.model.state_dict(),'dronestuff/updatedmultimodel.pth')

# multi_class_m.model.load_state_dict(torch.load('dronestuff/updatedmultimodel.pth'))



tile_path = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1_0.png'


test_predict = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1_0.png")
multi_class_m.config["score_thresh"] = 0.01


# predicted_raster = multi_class_m.predict_tile(tile_path, return_plot=True, 
#                                       patch_size = 600, patch_overlap = 0.10, 
#                                       color = (255, 100, 50), thickness = int(3)
#                                      )


# boxes = multi_class_m.predict_image(path=test_predict, return_plot = True, thickness=10, color = (0, 165, 255))
# predictions_df = multi_class_m.predict_image(path=test_predict, return_plot = False, thickness=10, color = (0, 165, 255))

# print(predicted_raster)



root_dir = os.path.dirname(csv_file)

# boxes = multi_class_m.predict_tile(path='/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1_0.png', return_plot = True, thickness=10, color = (0, 165, 255))
# # predictions_df = multi_class_m.predict_image(path=test_predict, return_plot = False, thickness=10, color = (0, 165, 255))
# plt.imshow(boxes)
# plt.show()

#/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno3.JPG
tile_path = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/waytoomanypix/low2anno.png'
# csv_file = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno2largeboxesfinal.csv'
csv = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/testeval.csv'
# predictcsv = csv
# image_path = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/waytoomanypix/Denseanno1.png'
root_dir = os.path.dirname(csv)



# img = Image.open(image_path)
# img = img.convert("RGB") # remove alpha
# image_array = np.asarray(img) # converting image to numpy array
# print(image_array.shape)
# # img.show()
# bgr = image_array[...,::-1].copy()
# m = main.deepforest
root= '/Users/aidanbrown/Desktop/Annolog/imgandcsv'

# multi_class_m.model.load_state_dict(torch.load('dronestuff/updatedmultimodel.pth'))
# multi_class_

# m.load_state_dict(main.deepforest)
results = multi_class_m.evaluate(csv_file=csv, root_dir=root, iou_threshold = 0.4)
print(results)


# predicted_raster = multi_class_m.predict_tile(raster_path=None, image=bgr, return_plot=True, 
#                                       patch_size = 400, patch_overlap = 0.10, 
#                                       color = (255, 100, 50), thickness = int(3)
#                                      )
# plt.imshow(predicted_raster)
# plt.show()
# predictions = multi_class_m.predict_file(csv, root_dir)
# ground_truth = pd.read_csv(csv)
# # image = multi_class_m.predict_image(path=img,return_plot=True) #,return_plot=True
# # plt.imshow(image[:,:,::-1])
# plot = visualize.plot_prediction_dataframe(predictions, ground_truth, root_dir, savedir=".")

# predicted_raster = multi_class_m.predict_tile(tile_path, return_plot=True, 
#                                       patch_size = 800, patch_overlap = 0.25, 
#                                       color = (255, 100, 50), thickness = int(3)
#                                      )
# # # np.rollaxis(tile_path, 0, 3)
# plt.imshow(predicted_raster)
# plt.show()

