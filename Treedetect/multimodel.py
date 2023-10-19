from deepforest import main
import os
import torch
import pytorch_lightning
import matplotlib.pyplot as plt
import numpy as np
import time
import pandas as pd
from PIL import Image
import multiprocessing

multiprocessing.set_start_method("fork")
dict_labels = {'Dead': 0, 'Alive': 1}

# csv_file = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/batch1train.csv")
# val_file = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/batch1val.txt")

multi_class_m = main.deepforest(num_classes=len(dict_labels), label_dict=dict_labels, config_file = "/Users/aidanbrown/Documents/dev/Treedetect/config/aidanconfig1.yml")
deepforest_release_model = main.deepforest()
deepforest_release_model.use_release()
multi_class_m.model.backbone.load_state_dict(deepforest_release_model.model.backbone.state_dict())
multi_class_m.model.head.regression_head.load_state_dict(deepforest_release_model.model.head.regression_head.state_dict())


# multi_class_m.config["train"]["csv_file"] = (csv_file)
# multi_class_m.config["train"]["root_dir"] = os.path.dirname((csv_file))
# multi_class_m.config["train"]["fast_dev_run"] = False
multi_class_m.config["batch_size"] = 32
# multi_class_m.config["train"]['epochs'] = 10
# multi_class_m.config["workers"] = 0


# multi_class_m.config["validation"]["csv_file"] = val_file
# multi_class_m.config["validation"]["root_dir"] = os.path.dirname(val_file)
# multi_class_m.config["validation"]["val_accuracy_interval"] = 1



# multi_class_m.model.load_state_dict(torch.load('models/mostacc.pth'))


# multi_class_m.create_trainer(log_every_n_steps=1)
# start_time = time.time()
# multi_class_m.trainer.fit(multi_class_m)
# assert multi_class_m.num_classes == len(dict_labels)

# print(f"--- Training on CPU: {(time.time() - start_time):.2f} seconds ---")

# torch.save(multi_class_m.model.state_dict(),'models/harlanmodel1.pth')


# after = main.deepforest.load_from_checkpoint("{}/checkpoint.pl".format(tmpdir))
# pred_after_reload = after.predict_image(path = img_path)


multi_class_m.model.load_state_dict(torch.load('models/mostacc.pth'))


# tile_path = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1_0.png'

# test_predict = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1_0.png")
# multi_class_m.config["score_thresh"] = 0.01

# root_dir = os.path.dirname(csv_file)

tile_path = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/waytoomanypix/low2anno.png'

csv = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/testeval.csv'
# csv = '/Users/aidanbrown/Desktop/Annolog/Potential_testing_images/val_dense.csv'

root_dir = os.path.dirname(csv)


root= '/Users/aidanbrown/Desktop/Annolog/imgandcsv'
# root = '/Users/aidanbrown/Desktop/Annolog/Potential_testing_images'


results = multi_class_m.evaluate(csv_file=csv, root_dir=root, iou_threshold = 0.4)
print(results)



image = multi_class_m.predict_image(path="/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1_0.png",return_plot=True,color = (255, 100, 50)) #,return_plot=True

# image = multi_class_m.predict_image(path='/Users/aidanbrown/Desktop/Annolog/Potential_testing_images/Val_Dense.png',return_plot=True)
plt.imshow(image)
plt.show()




# predicted_raster = multi_class_m.predict_tile(tile_path, return_plot=False, 
#                                       patch_size = 500, patch_overlap = 0.10, 
#                                       color = (255, 100, 50), thickness = int(3)
#                                      )

# print(predicted_raster)

# predicted_raster = multi_class_m.predict_tile(tile_path, return_plot=True, 
#                                       patch_size = 600, patch_overlap = 0.10, 
#                                       color = (255, 100, 50), thickness = int(3)
#                                      )


# boxes = multi_class_m.predict_image(path=test_predict, return_plot = True, thickness=10, color = (0, 165, 255))
# predictions_df = multi_class_m.predict_image(path=test_predict, return_plot = False, thickness=10, color = (0, 165, 255))

# print(predicted_raster)

