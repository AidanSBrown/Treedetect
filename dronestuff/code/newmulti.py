from deepforest import main, utilities, get_data, preprocess
import os
import torch
import matplotlib.pyplot as plt
import numpy as np
import time



dict_labels = {'Dead': 0, 'Alive': 1}

csv_file = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/testpixsizeadj.txt")
val_file = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/UltimateValidation.csv")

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


# multi_class_m.config["validation"]["csv_file"] = val_file
# multi_class_m.config["validation"]["root_dir"] = os.path.dirname(val_file)
# multi_class_m.config["validation"]["val_accuracy_interval"] = 1



# multi_class_m.create_trainer(log_every_n_steps=1)
# start_time = time.time()
# multi_class_m.trainer.fit(multi_class_m)
# assert multi_class_m.num_classes == len(dict_labels)

# print(f"--- Training on CPU: {(time.time() - start_time):.2f} seconds ---")

# torch.save(multi_class_m.model.state_dict(),'dronestuff/newmultimodel.pth')

multi_class_m.model.load_state_dict(torch.load('dronestuff/newmultimodel.pth'))



tile_path = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1.JPG'


test_predict = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1.JPG")
multi_class_m.config["score_thresh"] = 0.0001


# predicted_raster = multi_class_m.predict_tile(tile_path, return_plot=True, 
#                                       patch_size = 600, patch_overlap = 0.10, 
#                                       color = (255, 100, 50), thickness = int(3)
#                                      )


# boxes = multi_class_m.predict_image(path=test_predict, return_plot = True, thickness=10, color = (0, 165, 255))
# predictions_df = multi_class_m.predict_image(path=test_predict, return_plot = False, thickness=10, color = (0, 165, 255))

# print(predicted_raster)



root_dir = os.path.dirname(csv_file)

# boxes = multi_class_m.predict_tile(path='/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1.JPG', return_plot = True, thickness=10, color = (0, 165, 255))
# # predictions_df = multi_class_m.predict_image(path=test_predict, return_plot = False, thickness=10, color = (0, 165, 255))
# plt.imshow(boxes)
# plt.show()

#/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno3.JPG
tile_path = '/Users/aidanbrown/Desktop/2019_YELL_2_528000_4978000_image_crop2.png'
# csv_file = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno2largeboxesfinal.csv'

# results = multi_class_m.evaluate(csv_file, root_dir, iou_threshold = 0.4)
# print(results)

predicted_raster = multi_class_m.predict_tile(tile_path, return_plot=True, 
                                      patch_size = 800, patch_overlap = 0.25, 
                                      color = (255, 100, 50), thickness = int(3)
                                     )
# # np.rollaxis(tile_path, 0, 3)
plt.imshow(predicted_raster)
plt.show()

