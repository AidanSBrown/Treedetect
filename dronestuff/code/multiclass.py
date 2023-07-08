from deepforest import main, utilities
import os
import torch
import matplotlib.pyplot as plt
import numpy as np

m = main.deepforest(num_classes=2, label_dict={"Alive":0,"Dead":0})
deepforest_release_model = main.deepforest()
deepforest_release_model.use_release()
m.model.backbone.load_state_dict(deepforest_release_model.model.backbone.state_dict())
m.model.head.regression_head.load_state_dict(deepforest_release_model.model.head.regression_head.state_dict())

annotations_file = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/mixsample2classes.txt'

m.config["train"]["csv_file"] = annotations_file 
m.config["train"]["root_dir"] = os.path.dirname(annotations_file)
m.config["train"]["fast_dev_run"] = True
m.config["batch_size"] = 2

m.config["validation"]["csv_file"] = annotations_file
m.config["validation"]["root_dir"] = os.path.dirname(annotations_file)
m.config["validation"]["val_accuracy_interval"] = 1

# m.create_trainer()
# m.trainer.fit(m)
# assert m.num_classes == 2


# torch.save(m.model.state_dict(),'dronestuff/multimodel.pth')

# m = main.deepforest()
m = main.deepforest(num_classes=2, label_dict={"Alive":1,"Dead":0})
m.model.load_state_dict(torch.load('dronestuff/newmultimodel.pth'))
# model = torch.load('dronestuff/multimodel.pth')


csv_file = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1boxclasses.csv")
root_dir = os.path.dirname(csv_file)
m.config["score_thresh"] = 0.0001

tile_path = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1.JPG'

results = m.evaluate(csv_file, root_dir, iou_threshold = 0.4)
print(results)

predicted_raster = m.predict_tile(tile_path, return_plot=True, 
                                      patch_size = 600, patch_overlap = 0.10, 
                                      color = (255, 100, 50), thickness = int(3)
                                     )
# np.rollaxis(tile_path, 0, 3)
plt.imshow(predicted_raster)
plt.show()

