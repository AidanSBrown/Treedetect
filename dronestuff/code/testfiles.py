from deepforest import main, utilities
import os
import torch

# Initialize DeepForest model
m = main.deepforest(num_classes=2, label_dict={"Dead": 0, "Alive": 1})

# Load pre-trained model weights
deepforest_release_model = main.deepforest()
deepforest_release_model.use_release()
m.model.backbone.load_state_dict(deepforest_release_model.model.backbone.state_dict())
m.model.head.regression_head.load_state_dict(deepforest_release_model.model.head.regression_head.state_dict())

# Set configuration for training
annotations_file = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/mixsample2classes.txt'
m.config["train"]["epochs"] = 6
m.config["train"]["csv_file"] = annotations_file
m.config["train"]["root_dir"] = os.path.dirname(annotations_file)
m.config["train"]["fast_dev_run"] = False
m.config["batch_size"] = 2

# Set configuration for validation
m.config["validation"]["csv_file"] = annotations_file
m.config["validation"]["root_dir"] = os.path.dirname(annotations_file)
m.config["validation"]["val_accuracy_interval"] = 1

# # Create trainer and fit the model
# m.create_trainer()
# m.trainer.fit(m)
# assert m.num_classes == 2

# # Save the trained model
# torch.save(m.model.state_dict(), 'dronestuff/multimodel.pth')

# Load the trained model
# model = main.deepforest()

m = main.deepforest(num_classes=2, label_dict={"Dead": 0, "Alive": 1})

m.model.load_state_dict(torch.load('dronestuff/multimodel.pth'))

# Evaluate the model on a CSV file
csv_file = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/mixsample2classes.txt'
root_dir = os.path.dirname(csv_file)

results = m.evaluate(csv_file, root_dir, iou_threshold=0.4)
print(results)
