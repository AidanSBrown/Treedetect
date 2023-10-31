import argparse
import predictions
import deepforest


def train(tile, pics):
    # Implement functionality for training
    print(f"Train function called with arguments: tile={tile}, pics={pics}")

def predict(otype, string):
    # Implement functionality for prediction

    predicted_raster = predictions.predicting(
                                     otype,
                                     string, 
                                     return_plot=True
                                     )

    # print(predicted_raster)
    print(f"Predict function called with arguments: otype={otype}, string={string}")
    return predicted_raster

def main():
    parser = argparse.ArgumentParser(description="Command-line tool for Treedetect package")
    
    # Create subparsers for different commands
    subparsers = parser.add_subparsers(dest="command", title="Commands", description="Available commands")
    
    # Subparser for the "train" command
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument("tile", help="Specify the tile argument")
    train_parser.add_argument("pics", nargs="+", help="Specify one or more pic arguments")
    
    # Subparser for the "predict" command
    predict_parser = subparsers.add_parser("predict", help="Make treecrown predictions with model")
    predict_parser.add_argument("otype", help="Specify object type (tile or image)")
    predict_parser.add_argument("string", help="Specify the path to the object")
    
    args = parser.parse_args()

    if args.command == "train":
        train(args.tile, args.pics)
    elif args.command == "predict":
        predict(args.otype, args.string)

if __name__ == "__main__":
    main()



# To run: python Treedetect/commandline.py -h


# Notes :
#       
#    The train tool should point to the full annotation to csv pipeline
#    Point to the other python files, keep most of the code in there
# 
