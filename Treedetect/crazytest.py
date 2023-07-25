from deepforest import main
import os
import time
import torch

m = main.deepforest(num_classes=2, label_dict={"Alive":0,"Dead":0})
deepforest_release_model = main.deepforest()
deepforest_release_model.use_release()
m.model.backbone.load_state_dict(deepforest_release_model.model.backbone.state_dict())
m.model.head.regression_head.load_state_dict(deepforest_release_model.model.head.regression_head.state_dict())

# m.config["train"]["csv_file"] = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/batch1train.csv' 
# m.config["train"]["root_dir"] = os.path.dirname('/Users/aidanbrown/Desktop/Annolog/imgandcsv/batch1train.csv')
# m.config["train"]["fast_dev_run"] = False
# m.config["batch_size"] = 8
    
# m.config["validation"]["csv_file"] = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/batch1val.txt' 
# m.config["validation"]["root_dir"] = os.path.dirname('/Users/aidanbrown/Desktop/Annolog/imgandcsv/batch1val.txt')
# m.config["validation"]["val_accuracy_interval"] = 1

# m.config["train"]['epochs'] = 3
m.config["workers"] = 0

# m.create_trainer()
# m.trainer.fit(m)
# assert m.num_classes == 2

# start_time = time.time
# print(f"--- Training on CPU: {(time.time() - start_time):.2f} seconds ---")

# torch.save(m.model.state_dict(),'models/testing.pth')



m = main.deepforest(num_classes=2, label_dict={"Alive":1,"Dead":0})
m.model.load_state_dict(torch.load('models/testing.pth'))
m.config["score_thresh"] = 0.01
m.config["workers"] = 0

csv = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/testeval.csv'


root= '/Users/aidanbrown/Desktop/Annolog/imgandcsv'



results = m.evaluate(csv_file=csv, root_dir=root, iou_threshold = 0.4)
print(results)

