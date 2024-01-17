import argparse
import torch
import matplotlib.pyplot as plt
from deepforest import main as df
from classes import Inputtraining as training
# importing name as is conflicts with main function


def predict_tile(model, string, return_plot=False):
    # Implement functionality for prediction

   
    predicted_raster = model.predict_tile(raster_path=string, return_plot=return_plot, 
                                      patch_size = 500, patch_overlap = 0.10, 
                                      color = (255, 100, 50), thickness = int(3)
                                     )
        # plt.imshow(predicted_raster)
    print(f"Predict function called with arguments: string = {string}, return_plot = {return_plot}")
    return predicted_raster

  


def train(tile, pics):
    # Implement functionality for training
    trainmodel = training(tile, pics)
    
    # take tile image and pictures 
    # Add geolocate if tile?



    print(f"Train function called with arguments: tile={tile}, pics={pics}")



def main():

    dict_labels = {'Dead': 0, 'Alive': 1}

    multi_class_m = df.deepforest(num_classes=len(dict_labels), 
                                    label_dict=dict_labels, 
                                    config_file = "/Users/aidanbrown/Documents/dev/Treedetect/config/aidanconfig1.yml")
    multi_class_m.model.load_state_dict(torch.load('models/mostacc.pth'))


    parser = argparse.ArgumentParser(description="Command-line tool for Treedetect package")
    
    # Create subparsers for different commands
    subparsers = parser.add_subparsers(dest="command", title="Commands", description="Available commands")
    
    # Subparser for the "train" command
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument("shapefile", help="path to .shp file annotations",
                              type=str)
    train_parser.add_argument("image", nargs="+",
                              choices=["image", "dataframe"],
                               help="Specify one or more pic arguments")
    
    # Subparser for the "predict_tile" command
    predict_parser = subparsers.add_parser("predict_tile", help="Make treecrown predictions of a tile image with model")
    predict_parser.add_argument("string", 
                                type=str,
                                help="Specify the path to the object")
    predict_parser.add_argument("return_plot", 
                                choices=["image", "dataframe"],
                                default="image",
                                help="Specify whether you want model to return an image with plotted predictions or to return a dataframe with predictions)")
    
    args = parser.parse_args()
    # string = args.string

    # if args.command == "train":
    #     train(args.tile, args.pics)
    # elif args.command == "predict_tile":
    #     predict_tile(model=multi_class_m,
    #                  string=string)

    if args.return_plot == "image":
     plot = predict_tile(model=multi_class_m,
                         string=args.string, 
                         return_plot=True)
     plt.imshow(plot)
     plt.show()
      
    elif args.return_plot == "dataframe":
        predictionsdf = predict_tile(model=multi_class_m,
                     string=args.string,
                     return_plot=False)
        print (predictionsdf)
        


if __name__ == "__main__":
    main()





# To run: python Treedetect/commandline.py -h


# Notes :
#       
#    The train tool should point to the full annotation to csv pipeline
#    Point to the other python files, keep most of the code in there
# 
