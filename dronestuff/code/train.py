from deepforest import main
from deepforest import get_data
import os
import matplotlib.pyplot as plt
import time
import torch
import yaml
model = main.deepforest()
model.use_release()


# Example run with short training
annotations_file = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno1boxes.csv'

model.config["epochs"] = 5
model.config["save-snapshot"] = False
model.config["train"]["csv_file"] = annotations_file
model.config["train"]["root_dir"] = os.path.dirname(annotations_file)

model.create_trainer()

start_time = time.time()

model.trainer.fit(model)

print(f"--- Training on CPU: {(time.time() - start_time):.2f} seconds ---")

# model.save_model("dronestuff/testsavemodel.pth")
#/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno1boxes.csv'


csv_file = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno1boxes.csv")
root_dir = os.path.dirname(csv_file)
results = model.evaluate(csv_file, root_dir, iou_threshold = 0.4)
print(results)





# file_path = 'dronestuff/results.yaml'
# with open(file_path, 'w') as file:
#     yaml.dump(results, file)


#model.load
# model.config["epochs"] = 10  
# model.create_trainer()
# model.trainer.fit(model)


# model = torch.load("dronestuff/testsavemodel.pth")
# print(model)