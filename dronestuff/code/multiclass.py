from deepforest import main
import os
import torch

m = main.deepforest(num_classes=2, label_dict={"Alive":0,"Dead":0})
deepforest_release_model = main.deepforest()
deepforest_release_model.use_release()
m.model.backbone.load_state_dict(deepforest_release_model.model.backbone.state_dict())
m.model.head.regression_head.load_state_dict(deepforest_release_model.model.head.regression_head.state_dict())


annotations_file = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/mixsample2classes.txt'


m.config["train"]["epochs"] = 6
m.config["train"]["csv_file"] =  annotations_file
m.config["train"]["root_dir"] = os.path.dirname(annotations_file)
m.config["train"]["fast_dev_run"] = False
m.config["batch_size"] = 2

m.config["validation"]["csv_file"] = annotations_file
m.config["validation"]["root_dir"] = os.path.dirname(annotations_file)
m.config["validation"]["val_accuracy_interval"] = 1

m.create_trainer()
m.trainer.fit(m)
assert m.num_classes == 2

torch.save(m.model.state_dict(),'dronestuff/multimodel.pth')

m.save_model("dronestuff/testsavemodel.pth")


# # model = main.deepforest()
m.model.load_state_dict(torch.load('dronestuff/multimodel.pth'))
# torch.load('dronestuff/multimodel.pth')

csv_file = ('/Users/aidanbrown/Desktop/Annolog/imgandcsv/low1boxclasses.csv')
root_dir = os.path.dirname(csv_file)

results = m.evaluate(csv_file, root_dir, iou_threshold = 0.4)
print(results)


