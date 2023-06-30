from deepforest import main, utilities
import os



m = main.deepforest(num_classes=2,label_dict={"Dead":0,"Alive":1})


deepforest_release_model = main.deepforest()
deepforest_release_model.use_release()
m.model.backbone.load_state_dict(deepforest_release_model.model.backbone.state_dict())
m.model.head.regression_head.load_state_dict(deepforest_release_model.model.head.regression_head.state_dict())


annotations_file = '/Users/aidanbrown/Desktop/Annolog/imgandcsv/mixanno1boxes.csv'


m.config["train"]["csv_file"] =  annotations_file
m.config["train"]["root_dir"] = os.path.dirname(annotations_file)
m.config["train"]["fast_dev_run"] = True
m.config["batch_size"] = 2
    
# m.config["validation"]["csv_file"] = get_data("testfile_multi.csv") 
# m.config["validation"]["root_dir"] = os.path.dirname(get_data("testfile_multi.csv"))
# m.config["validation"]["val_accuracy_interval"] = 1

m.create_trainer()
m.trainer.fit(m)
assert m.num_classes == 2



