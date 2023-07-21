from deepforest import main, visualize
from deepforest import get_data
import os
import matplotlib.pyplot as plt
import time
import torch
import yaml
import tempfile
model = main.deepforest(config_file="/Users/aidanbrown/Documents/dev/Treedetect/config/aidanconfig1.yml")
model.use_release()


train_file = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/testsingleclasstrain.txt'
val_file = "/Users/aidanbrown/Desktop/Annolog/imgandcsv/testsingleclassval.csv"

model.config["train"]["epochs"] = 5
model.config["train"]["fast_dev_run"] = True
model.config["save-snapshot"] = True
model.config["train"]["csv_file"] = train_file
model.config["train"]["root_dir"] = os.path.dirname(train_file)


# model.config["validation"]["csv_file"] = val_file
# model.config["validation"]["root_dir"] = os.path.dirname(val_file)
# model.config["validation"]["val_accuracy_interval"] = 10





model.create_trainer()

model.use_release()

start_time = time.time()
model.trainer.fit(model)

print(f"--- Training on CPU: {(time.time() - start_time):.2f} seconds ---")

torch.save(model.model.state_dict(),'dronestuff/testsavemodel.pth')


# model.save_model("dronestuff/testsavemodel.pth")
#/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno1boxes.csv'
#model.state_dict(),

model.config["score_thresh"] = 0.000001



# model = main.deepforest()
model.model.load_state_dict(torch.load('dronestuff/testsavemodel.pth'))

csv_file = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/singletest.csv")
root_dir = os.path.dirname(csv_file)



results = model.evaluate(csv_file, root_dir, iou_threshold = 0.4)
print(results)


# visualize.plot_prediction_dataframe(predictions, ground_truth, root_dir = os.path.dirname(csv_file))



# file_path = 'dronestuff/results.yaml'
# with open(file_path, 'w') as file:
#     yaml.dump(results, file)


#model.load
# model.config["epochs"] = 10  
# model.create_trainer()
# model.trainer.fit(model)


# model = torch.load("dronestuff/testsavemodel.pth")
# print(model)