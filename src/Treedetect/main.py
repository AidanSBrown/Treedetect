import argparse
# from Treedetect.oldcode.classes import InputTraining as training
from . import liveanddeadmodels as mort
from PIL import Image
import os

# importing deepforest main like usual conflicts with main function


def main():

    parser = argparse.ArgumentParser(
        description="Command-line tool for Treedetect package")

    subparsers = parser.add_subparsers(dest="command",
                                       title="Commands",
                                       description="Available Commands")

    # Subparser for the mask area fn
    mask_parser = subparsers.add_parser(
        "maskarea", help="Append mask area of a tree to df")
    mask_parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Specify the path to the image file to calculate mask areas from. Required.")
    mask_parser.add_argument(
        "--model_path",
        type=str,
        help="Specify the path to the SAM model to use for mask area calculation")
    mask_parser.add_argument("--shapefile_outpath",
                             type=str,
                             required=False,
                             help="Specify the path to save the shapefile of the mask. If not provided, will not save.")
    mask_parser.add_argument(
        "--csv_path",
        type=str,
        required=True,
        help="Specify the path to the CSV file containing bounding boxes to calculate mask areas")
    mask_parser.add_argument(
        "--real_area",
        required=False,
        help="If set, calculate real-world area (requires image_path to be specified) instead of pixel area")

    # Subparser for the predict_tile command
    predict_parser = subparsers.add_parser(
        "predict", help="Make treecrown predictions of a tile image with model")
    predict_parser.add_argument("--image_path",
                                type=str,
                                help="Specify the path to the object")

    predict_parser.add_argument(
        "--return_plot",
        choices=[
            "image",
            "dataframe"],
        default="dataframe",
        help="Specify whether you want model to return an image with plotted predictions or to return a dataframe with predictions)")

    # Subparser for the train command
    train_parser = subparsers.add_parser(
        "train", help="Train the model on an image and return a .pth file of the model")
    train_parser.add_argument("--modeltype",
                              choices=[
                                  "live",
                                  "dead"],
                              default="live",
                              help="Specify whether training a live or dead model")
    train_parser.add_argument("--csv_file",
                              nargs='?',
                              help="path to csv file with annotations for model training",
                              type=str)
    train_parser.add_argument("--val_file",
                              nargs='?',
                              help="path to csv file with annotations for training validation (validation optional)",
                              type=str)
    train_parser.add_argument("--model",
                              nargs='?',
                              help="path to a .pth model to further train on",
                              type=str)
    train_parser.add_argument("--workers",
                              default=0,
                              help="number of CPU dataloader workers (match --cpus-per-task on a SLURM job)",
                              type=int)
    train_parser.add_argument("--batch_size",
                              default=None,
                              help="training batch size (defaults to 32 for live, 16 for dead if not set)",
                              type=int)
    train_parser.add_argument("--max_epochs",
                              default=None,
                              help="max training epochs, subject to early stopping on map_50 (defaults to 20 for live, 50 for dead if not set)",
                              type=int)
    train_parser.add_argument("--run_name",
                              default=None,
                              help="unique name for this run's checkpoint/log files, so sweeps don't overwrite each other (defaults to 'livemodel'/'deadmodel')",
                              type=str)
    train_parser.add_argument("--output_dir",
                              default=".",
                              help="root directory for the models/ and logs/ subfolders this run writes to (e.g. scratch space)",
                              type=str)
    train_parser.add_argument("--train_score_thresh",
                              default=0.1,
                              help="dead model only: score_thresh to use during training/validation, overriding the config's deployment threshold (see DeadModel.train docstring)",
                              type=float)
    train_parser.add_argument("--patience",
                              default=None,
                              help="epochs to wait for map_50 improvement before early stopping (defaults to 5 for live, 20 for dead if not set)",
                              type=int)

    # Subparser for bigtrain function
    bigtrain_parser = subparsers.add_parser(
        "bigtrain", help="Train multiple models on different batch sizes from 8 to 64, saving a model of each")

    # train csv args
    bigtrain_parser.add_argument("--batch_1_csv",
                                 help="first training batch csv",
                                 type=str)
    bigtrain_parser.add_argument("--batch_2_csv",
                                 help="first training batch csv",
                                 type=str)
    bigtrain_parser.add_argument("--batch_3_csv",
                                 help="first training batch csv",
                                 type=str)
    bigtrain_parser.add_argument("--batch_4_csv",
                                 help="first training batch csv",
                                 type=str)

    # validation args
    bigtrain_parser.add_argument("--val_1_csv",
                                 help="first training batch csv",
                                 type=str)
    bigtrain_parser.add_argument("--val_2_csv",
                                 help="first training batch csv",
                                 type=str)
    bigtrain_parser.add_argument("--val_3_csv",
                                 help="first training batch csv",
                                 type=str)
    bigtrain_parser.add_argument("--val_4_csv",
                                 help="first training batch csv",
                                 type=str)

    # test parser
    testing_parser = subparsers.add_parser(
        "test", help="Test model recall and precision")
    testing_parser.add_argument("--model",
                                help="the model to be tested",
                                type=str)
    testing_parser.add_argument("--testfile_list",
                                help="list of testing image paths, will average the results of each test",
                                type=list)
    testing_parser.add_argument("--testfile",
                                help="single testfile to get recall and accuracy from",
                                type=list)

    # GFForm parser
    gfform_parser = subparsers.add_parser(
        "gfform", help="Track tree death / forest change over multiple years")

    # train csv args
    gfform_parser.add_argument("--tile1",
                               help="path to oldest tile in dataset",
                               type=str)
    gfform_parser.add_argument("--tile2",
                               help="path to tile in dataset",
                               type=str)
    gfform_parser.add_argument("--tile3",
                               help="path to most recent tile in dataset",
                               type=str)

    # parse args
    args = parser.parse_args()

    if args.command is None:
        # If no command is provided, print help and exit
        parser.print_help()
        return

    if args.command == "maskarea":
        """
        Call the maskarea function from the segmentarea module.
        This function calculates the crown area of trees based on the provided image and CSV file.
        """

        # Ensure output paths are properly handled
        output_csv = os.path.join(os.path.dirname(args.csv_path), f"{os.path.splitext(os.path.basename(args.csv_path))[0]}_crownareas.csv")

        if args.shapefile_outpath:
            output_shapefile = args.shapefile_outpath
        else:
            output_shapefile = os.path.join(os.path.dirname(args.csv_path),
                                            f"{os.path.splitext(os.path.basename(args.csv_path))[0]}_treemasks.shp")

        # Call the crownarea function
        from segmentarea import crownarea
        df = crownarea(
            model_path=args.model_path,
            csv_path=args.csv_path,
            image_path=args.image_path,
            shapefile_outpath=output_shapefile
        )

        # Save the resulting dataframe to a CSV file
        if os.path.exists(output_csv):
            print(f"Warning: {output_csv} already exists and will be overwritten.")
        df.to_csv(output_csv, index=False)
        print(f"Crown areas saved to {output_csv}")

        # Notify about shapefile output
        if os.path.exists(output_shapefile):
            print(f"Shapefile saved to {output_shapefile}")

    if args.command == "train":

        if args.modeltype == "live":
            batch_size = args.batch_size if args.batch_size is not None else 32
            max_epochs = args.max_epochs if args.max_epochs is not None else 20
            run_name = args.run_name if args.run_name is not None else "livemodel"
            patience = args.patience if args.patience is not None else 5

            if args.model:
                model = mort.LiveModel(model=args.model, workers=args.workers)
            else:
                model = mort.LiveModel(workers=args.workers)

            model.train(validation_path=args.val_file,
                        csv_annotations=args.csv_file,
                        max_epochs=max_epochs,
                        run_name=run_name,
                        output_dir=args.output_dir,
                        patience=patience,
                        trainingparameters={"batch_size": batch_size, "epochs": max_epochs})

        if args.modeltype == "dead":
            batch_size = args.batch_size if args.batch_size is not None else 16
            max_epochs = args.max_epochs if args.max_epochs is not None else 50
            run_name = args.run_name if args.run_name is not None else "deadmodel"
            patience = args.patience if args.patience is not None else 20

            if args.model:
                model = mort.DeadModel(model=args.model, workers=args.workers)
            else:
                model = mort.DeadModel(workers=args.workers)

            model.train(validation_path=args.val_file,
                        csv_annotations=args.csv_file,
                        max_epochs=max_epochs,
                        run_name=run_name,
                        output_dir=args.output_dir,
                        train_score_thresh=args.train_score_thresh,
                        patience=patience,
                        trainingparameters={"batch_size": batch_size, "epochs": max_epochs})
        else:
            Warning("Defaulting to using live model")

    if args.command == "predict":
        if args.return_plot == "image":
            plot = True
        elif args.return_plot == "dataframe":
            plot = False

        predict = mort.MortalityPrediction(
            livemodel="models/livemodel2.pth",
            deadmodel='models/deadmodel9.pth',
            workers=0)

        figure = predict.predict(tile_path=args.image_path,
                                 return_imageplot=plot)

        # give the right outputs whether it is returning an image or a dataframe
        if plot:
            im = Image.fromarray(figure)
            im.save(f"{os.path.abspath(args.image_path)}_image.png")
        else:
            figure.to_csv(f"{os.path.abspath(args.image_path)}_dataframe.csv")

    if args.command == "bigtrain":
        from utils import bigtrain
        bigtrain(batch_1_csv=args.batch_1_csv, val_1_csv=args.val_1_csv,
                 batch_2_csv=args.batch_2_csv, val_2_csv=args.val_2_csv,
                 batch_3_csv=args.batch_3_csv, val_3_csv=args.val_3_csv,
                 batch_4_csv=args.batch_4_csv, val_4_csv=args.val_4_csv)

    if args.command == "test":
        # model = training(model=args.model)
        if args.testfile_list:
            model.evaluate(testfile_list=args.testfile_list)
        if args.testfile:
            model.evaluate(testfile=args.testfile)


if __name__ == "__main__":
    main()

# Command line examples

# To run: python Treedetect/main.py -h

# python3 main.py maskarea --image_path "/lustre/CCAS/gedanlab/Aidanproj/data/aidanproj/Jun_2023.tif" --csv_path "/lustre/CCAS/gedanl$

# python Treedetect/main.py predict --image_path "/path/to/tile_image.jpg" --live_patch_size 2000 --dead_patch_size 1500 --return_plot image


# python Treedetect/main.py train
# --image_path "~/Desktop/Annolog/imgandcsv/negativesample2.JPG"  No image path needed
# --csv_file "~/Desktop/Annolog/imgandcsv/negativesample2box.csv"
# --val_file "~/Desktop/Annolog/imgandcsv/negativanno.csv"

# Example use:
# python Treedetect/main.py predict_tile --image_path "~/Desktop/Annolog/imgandcsv/low1.JPG" --return_plot image

# Treedetect train --modeltype dead --model "models/deadmodel8.pth" --csv_file "" --val_file ""
# Treedetect train --modeltype dead --csv_file
# "~/Desktop/Annolog/Phase2anno/Phase2train_dead.csv"
# --val_file
# "~/Desktop/Annolog/Phase2anno/Phase2val_dead.csv"
