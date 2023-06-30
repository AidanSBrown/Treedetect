from deepforest import main
from deepforest import get_data
import os
import matplotlib.pyplot as plt
import time
import torch
import yaml
import tempfile
# model = main.deepforest()
# model.use_release()

csv_file = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1boxclasses.csv'

m = main.deepforest(num_classes=2, label_dict={"Alive":0,"Dead":0})
deepforest_release_model = main.deepforest()
deepforest_release_model.use_release()
m.model.backbone.load_state_dict(deepforest_release_model.model.backbone.state_dict())
m.model.head.regression_head.load_state_dict(deepforest_release_model.model.head.regression_head.state_dict())

m.config["train"]["csv_file"] = get_data("testfile_multi.csv") 
m.config["train"]["root_dir"] = os.path.dirname(get_data("testfile_multi.csv"))
m.config["train"]["fast_dev_run"] = True
m.config["batch_size"] = 2
    
m.config["validation"]["csv_file"] = get_data("testfile_multi.csv") 
m.config["validation"]["root_dir"] = os.path.dirname(get_data("testfile_multi.csv"))
m.config["validation"]["val_accuracy_interval"] = 1

m.create_trainer()
m.trainer.fit(m)
assert m.num_classes == 2

root_dir = os.path.dirname(csv_file)

results = m.evaluate(csv_file, root_dir, iou_threshold = 0.4)
print(results)