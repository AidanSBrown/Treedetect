from .utils import csvannotoshp, removemarsh
from .coordref import geo_convert
from . import coordref as c
import pandas as pd
from deepforest import main, utilities
import torch
import os
import time
import numpy as np
from .utils import alphabandconvert, compute_iou
import pandas.api.types as ptypes
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from deepforest.evaluate import evaluate_boxes
from tqdm import tqdm
from .utils import patch_size_from_raster
from deepforest.visualize import plot_results
import glob
from shapely.geometry import box
from shapely import wkt
from deepforest.model import CropModel 
import geopandas as gpd
import rasterio as rio
from shapely.geometry import Polygon
import albumentations as A
from albumentations.pytorch import ToTensorV2
from deepforest import dataset


from torchvision import transforms
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint


def _bp():
    return A.BboxParams(format="pascal_voc", label_fields=["category_ids"])

def get_transform(augment):
    if augment:
        return A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.8),
            A.RandomGamma(gamma_limit=(70, 150), p=0.5),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=25, val_shift_limit=15, p=0.5),
            A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
            ToTensorV2(),
        ], bbox_params=_bp())
    return A.Compose([ToTensorV2()], bbox_params=_bp())

dataset.get_transform = get_transform


from pathlib import Path as _Path
_CONFIG_DIR = _Path(__file__).resolve().parents[2] / "config"   # repo-root/config, independent of cwd


def _cfg(name):
    """Absolute path to a deepforest config in the repo's config/ dir (works from any cwd)."""
    return str(_CONFIG_DIR / name)


class LiveModel():

    def __init__(self,
                 model=None,
                 workers=0):
        """
        Live model for live tree prediction, based on deepforest model with some additional training
        """

        self.workers = workers
        label_dict = {"Alive": 0}

        if model:
            m = main.deepforest(config_file=_cfg('livemodelconfig.yml'))
            m.model.load_state_dict(torch.load(model, map_location=torch.device("cpu")))
            m.label_dict = label_dict
            m.numeric_to_label_dict = {v: k for k, v in label_dict.items()}
            self.model = m
            print(f"using model provided:{model}")

        else:
            m = main.deepforest(config_file=_cfg('livemodelconfig.yml'))
            m.use_release()
            m.label_dict = label_dict
            m.numeric_to_label_dict = {v: k for k, v in label_dict.items()}
            self.model = m

    def init(self):
        """
        Returns a deepforest model for use
        """
        return self.model

    def train(self,
              csv_annotations=str,
              validation_path=None,
              max_epochs=20,
              run_name="livemodel",
              output_dir=".",
              patience=5,
              trainingparameters={"batch_size": 32,
                                  "epochs": 10}):
        """
        Train a livemodel, either from deepforest base model or another one provided in livemodel init

        args:
            csv_annotations: A path to csv file of annotations
            validation_path: option to add path to validation csv for model training validation
            run_name: identifies this run's checkpoint/log files, so parallel sweeps with
                different hyperparameters don't overwrite each other's outputs
            output_dir: root directory for the "models/" and "logs/" subfolders this run writes to
                (e.g. scratch space instead of a quota-limited home directory)
            patience: epochs to wait for map_50 improvement before early stopping

        Returns:
            A .ckpt model
        """

        self.model.config["train"]["csv_file"] = csv_annotations
        self.model.config["train"]["root_dir"] = os.path.dirname(csv_annotations)
        self.model.config["validation"]["csv_file"] = validation_path
        self.model.config["validation"]["root_dir"] = os.path.dirname(validation_path)

        self.model.config["batch_size"] = trainingparameters["batch_size"]
        self.model.config["workers"] = self.workers

        models_dir = os.path.join(output_dir, "models")
        logs_dir = os.path.join(output_dir, "logs")
        os.makedirs(models_dir, exist_ok=True)

        csv_logger = CSVLogger(save_dir=logs_dir, name=f"{run_name}_training_run")

        checkpoint_callback = ModelCheckpoint(
            monitor="map_50",
            dirpath=models_dir,
            filename=f"{run_name}-best",
            save_top_k=1,
            mode="max"
        )

        early_stopping_callback = EarlyStopping(
            monitor="map_50",
            patience=patience,
            mode="max"
        )

        trainer = self.model.create_trainer(
            logger=csv_logger,
            callbacks=[checkpoint_callback, early_stopping_callback],
            max_epochs=max_epochs
        )

        start_time = time.time()
        self.model.trainer.fit(self.model)
        
        print(f"--- Training complete in {(time.time() - start_time):.2f} seconds ---")

        # --- 4. Return the Path to the BEST Model ---
        # ModelCheckpoint knows the path to the best saved model
        best_model_path = checkpoint_callback.best_model_path
        print(f"The best model was automatically saved at: {best_model_path}")

        if best_model_path:
            best_model = main.deepforest.load_from_checkpoint(best_model_path)
            torch.save(best_model.model.state_dict(), os.path.join(models_dir, f"{run_name}-best.pth"))  # weights from the map_50-best epoch
        else:
            print(f"No checkpoint was saved (map_50 never logged - did you pass a validation_path?); "
                  f"{run_name}-best.pth will not be written.")

        torch.save(self.model.model.state_dict(), os.path.join(models_dir, f"{run_name}-final.pth")) # this saves the final model after training, not necessarily the best one

        return best_model_path

    def evaluate(self,
                 testfile_list=None,
                 iou_threshold=0.4):
        """
        Get the average recall and precision from a list of testing images

        args:
            testfile_list: A list of ground truth csv's to compare to model
            iou_threshold: Intersection over union for comparing ground truth to predicted
        """

        if not isinstance(testfile_list, list):
            raise TypeError(
                "testfile_list must be a list of strings that each represent a valid file path."
            )

        results = [
            self.model.evaluate(
                csv_file=this_file,
                root_dir=os.path.dirname(this_file),
                iou_threshold=iou_threshold
            ) for this_file in testfile_list
        ]

        recall_sum = 0
        precision_sum = 0
        count = 0

        for result in results:
            count += 1
            print(f"recall {count}: {result['box_recall']}")
            print(f"precision {count}: {result['box_precision']}")
            recall_sum += result["box_recall"]
            precision_sum += result["box_precision"]

        print(f"box recall avg: {recall_sum / (len(results))}")
        print(f"box precision avg: {precision_sum / (len(results))}")

        return {"box_recall": recall_sum / len(results), "box_precision": precision_sum / len(results)}


class DeadModel():

    def __init__(self,
                 model=None,
                 workers=0):
        """
        Dead model for Dead tree prediction, based on deepforest backbone with additional training
        """

        self.workers = workers
        label_dict = {"Dead": 0}

        if model:
            self.model = main.deepforest(label_dict={"Dead": 0}, config_file=_cfg('deadmodelconfig.yml'))
            self.model.model.load_state_dict(torch.load(model, map_location=torch.device("cpu")))
            print(f"using model provided:{model}")

        else:
            # Inatialize Deepforest model ( the model that you will modify its regression head )
            deepforest_release_model = main.deepforest()
            deepforest_release_model.use_release()

            deadmodel = main.deepforest(config_file=_cfg('deadmodelconfig.yml'))
            deadmodel.label_dict = label_dict
            deadmodel.numeric_to_label_dict = {v: k for k, v in label_dict.items()}
            self.model = deadmodel

            # Extract single class backbone
            deadmodel.model.backbone.load_state_dict(deepforest_release_model.model.backbone.state_dict())

            # load regression head in the new model
            deadmodel.model.head.regression_head.load_state_dict(deepforest_release_model.model.head.regression_head.state_dict())

            # Warm-start the classification head from the release model too, instead of
            # RetinaNet's default from-scratch init (a deliberately low-confidence prior meant
            # to stabilize training over many thousands of steps - far more than our small
            # datasets get through before early stopping). Both models use num_classes=1, so the
            # release classifier ("is this a tree") is a much better starting point to fine-tune
            # into "is this a dead tree" than pure noise.
            deadmodel.model.head.classification_head.load_state_dict(deepforest_release_model.model.head.classification_head.state_dict())
            self.model = deadmodel

    def init(self):
        """
        Returns a deepforest model for use (recognize that naming this init is henious)
        """
        return self.model

    def seemodel(self):
        print(self.model)

    def train(self,
              csv_annotations=str,
              validation_path=None,
              max_epochs=50,
              run_name="deadmodel",
              output_dir=".",
              train_score_thresh=0.1,
              patience=20,
              trainingparameters={"batch_size": 32,
                                  "epochs": 15}):
        """
        args:
            csv_annotations: A path to csv file of annotations
            validation_path: option to add path to validation csv for model training validation
            run_name: identifies this run's checkpoint/log files, so parallel sweeps with
                different hyperparameters don't overwrite each other's outputs
            output_dir: root directory for the "models/" and "logs/" subfolders this run writes to
                (e.g. scratch space instead of a quota-limited home directory)
            train_score_thresh: score_thresh to use while training, overriding the config's
                deployment threshold (deadmodelconfig.yml ships 0.35, tuned for a converged model).
                The classification head is warm-started from the release model, but still needs
                fine-tuning to separate "dead" from "alive" - confidence can sit below 0.35 early
                on, and map_50 (what EarlyStopping/ModelCheckpoint watch) would read 0 the whole
                time. The config's threshold is restored after training for deployment use.
            patience: epochs to wait for map_50 improvement before stopping. map_50 is all-or-
                nothing (0 until the model lands a correct detection above train_score_thresh at
                all), so on a small dataset it can legitimately stay at 0 for a while even as the
                underlying classification loss is dropping normally - too-low patience stops
                training before it ever gets a chance to cross that line.

            Returns: a .pth model
        """

        # train model on csv
        self.model.config["train"]["csv_file"] = (csv_annotations)
        self.model.config["train"]["root_dir"] = os.path.dirname((csv_annotations))
        self.model.config["train"]["fast_dev_run"] = False
        self.model.config["batch_size"] = trainingparameters["batch_size"]
        self.model.config["train"]['epochs'] = trainingparameters["epochs"]
        self.model.config["workers"] = self.workers

        deployment_score_thresh = self.model.model.score_thresh
        self.model.model.score_thresh = train_score_thresh

        if validation_path:
            # validation, if given
            self.model.config["validation"]["csv_file"] = validation_path
            self.model.config["validation"]["root_dir"] = os.path.dirname(validation_path)
            self.model.config["validation"]["val_accuracy_interval"] = 1

        models_dir = os.path.join(output_dir, "models")
        logs_dir = os.path.join(output_dir, "logs")
        os.makedirs(models_dir, exist_ok=True)

        # --- ADD THIS SECTION: Initialize Callbacks ---
        csv_logger = CSVLogger(save_dir=logs_dir, name=f"{run_name}_training_run")

        # Automatically save the best model based on map_50
        checkpoint_callback = ModelCheckpoint(
            monitor="map_50",
            dirpath=models_dir,
            filename=f"{run_name}-best",
            save_top_k=1,
            mode="max"
        )

        # Automatically stop training if map_50 doesn't improve for `patience` epochs
        early_stopping_callback = EarlyStopping(
            monitor="map_50",
            patience=patience,
            mode="max"
        )

        # --- UPDATE THIS SECTION: Create Trainer and Fit ---
        start_time = time.time()

        # Pass the logger and callbacks to the trainer
        # Set a high max_epochs and let EarlyStopping find the true optimal number
        trainer = self.model.create_trainer(
            logger=csv_logger,
            callbacks=[checkpoint_callback, early_stopping_callback],
            max_epochs=max_epochs
        )

        self.model.trainer.fit(self.model)

        print(f"--- Training complete in {(time.time() - start_time):.2f} seconds ---")

        self.model.model.score_thresh = deployment_score_thresh

        best_model_path = checkpoint_callback.best_model_path
        print(f"The best model was automatically saved at: {best_model_path}")

        if best_model_path:
            best_model = main.deepforest.load_from_checkpoint(best_model_path)
            torch.save(best_model.model.state_dict(), os.path.join(models_dir, f"{run_name}-best.pth"))  # weights from the map_50-best epoch
        else:
            print(f"No checkpoint was saved (map_50 never logged - did you pass a validation_path?); "
                  f"{run_name}-best.pth will not be written.")

        torch.save(self.model.model.state_dict(), os.path.join(models_dir, f"{run_name}-final.pth"))

        return best_model_path

    def evaluate(self,
                 testfile_list=None,
                 iou_threshold=0.4,
                 crownweight=False):
        """
        Get the average recall and precision from four testing images

        args:
            testfile_list: A list of ground truth csv's to compare to model
            iou_threshold: Intersection over union for comparing ground truth to predicted
            crownweight: If turned on, weights the recall and precision based on the number of crowns in each image, as opposed to weighting each equally
        """

        if not isinstance(testfile_list, list):
            raise TypeError(
                "testfile_list must be a list of strings that each represent a valid file path."
            )

        results = [
            self.model.evaluate(
                csv_file=this_file,
                root_dir=os.path.dirname(this_file),
                iou_threshold=iou_threshold
            ) for this_file in testfile_list
        ]

        recall_sum = 0
        precision_sum = 0
        count = 0

        for result in results:
            count += 1

            print(f"recall {count}: {result['box_recall']}")
            print(f"precision {count}: {result['box_precision']}")
            recall_sum += result["box_recall"]
            precision_sum += result["box_precision"]

        print(f"box recall avg: {recall_sum / (len(results))}")
        print(f"box precision avg: {precision_sum / (len(results))}")

        return {"box_recall": recall_sum / len(results), "box_precision": precision_sum / len(results)}


class MortalityPrediction:

    def __init__(self,
                 livemodel=str,
                 deadmodel=str,
                 cropmodel=str,
                 workers=0):
        """
        Combine live and dead tree predictions into one file/image

        args:
            livemodel: path to .pth live tree prediction model
            deadmodel: path to .pth standing dead tree prediction model

        """
        self.livemodel = LiveModel(model=livemodel, workers=workers)
        self.deadmodel = DeadModel(model=deadmodel, workers=workers)


        print(f"Loading CropModel from {cropmodel}...")
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.crop_model = CropModel.load_from_checkpoint(
            checkpoint_path=cropmodel,
            num_classes=2,
            strict=False
        )
        self.crop_model = self.crop_model.to(self.device)
        self.crop_model.eval() # Set to evaluation mode

        self.numeric_to_label_dict = {0: "Alive", 1: "Dead"}
        print(f"Using stable class mapping: {self.numeric_to_label_dict}")

        # 2. Store the necessary transforms as an attribute
        self.crop_transform = transforms.Compose([ 
            transforms.Resize([224, 224]),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        print("CropModel loaded successfully.")

    def _classify_crop(self, crop_image):
        """
        Uses the loaded CropModel to classify a single image crop.
        
        Args:
            crop_image (np.array): The image crop (in BGR format from OpenCV).
        
        Returns:
            str: The predicted label ("Alive" or "Dead").
        """
        # Convert from OpenCV BGR to PIL RGB
        image = Image.fromarray(cv2.cvtColor(crop_image, cv2.COLOR_BGR2RGB))
        
        # Apply transforms and add a batch dimension
        tensor = self.crop_transform(image).unsqueeze(0).to(self.device)

        # Get prediction
        with torch.no_grad():
            outputs = self.crop_model(tensor)
            _, preds = torch.max(outputs, 1)
            prediction_index = preds.cpu().numpy()[0]
        
        # Convert index back to the string label
        return self.numeric_to_label_dict[prediction_index]
    
    def predict(self,
                tile_path=str,
                return_imageplot=False,
                supress=True,
                thickness=3,
                andsave=None):
        """
        Predict a tile combining the use of a live and dead prediction models, overlaying results

        args:
            tile_path: path to tile
            return_imageplot: Returns NDarray that can be shown with plt.show with predictions, else returns dataframe of predictions
            live_patch_size:  Size of patches for livemodel prediction, see use in workflow for recommended size
            dead_patch_size: Size of patches for deadmodel prediction, recomended to be smaller than livemodel patch size
            supress: Supress predictions that overlap between the live and dead models, uses color ranges to classify overlapped predictions as live or dead
            andsave: Save also while plotting, give it path to save file to

        returns:
            Tile with bounding boxes of model predictions OR a dataframe of predictions
        """
        # Return Numpy array, remove alpha channel if there is one so it works with deepforest
        Image.MAX_IMAGE_PIXELS = None  # Prevent decompression bomb error when working with large tifs

        live_model = self.livemodel.init()
        dead_model = self.deadmodel.init()

        image_array = alphabandconvert(tile_path)

        live_patch_size=patch_size_from_raster(tile_path)
        dead_patch_size=patch_size_from_raster(tile_path)

        livepredictions = live_model.predict_tile(image=image_array,
                                                  patch_size=live_patch_size,
                                                  thickness=thickness)

        deadpredictions = dead_model.predict_tile(image=image_array,
                                                  patch_size=dead_patch_size,
                                                  thickness=thickness)

        if supress and not livepredictions.empty and not deadpredictions.empty:
            print("Resolving overlapping predictions with CropModel...")
            
            # Use sets for efficient tracking of rows to remove
            live_rows_to_remove = set()
            dead_rows_to_remove = set()

            for index, row in tqdm(livepredictions.iterrows(), total=len(livepredictions), desc='Suppressing Predictions'):
                if index in live_rows_to_remove:
                    continue

                for j, dead_row in deadpredictions.iterrows():
                    if j in dead_rows_to_remove:
                        continue
                    
                    iou = compute_iou(row.values[0:4], dead_row.values[0:4])

                    if iou > 0.5:
                        # Create a bounding box for the union of the two overlapping boxes
                        union_xmin = int(min(row['xmin'], dead_row['xmin']))
                        union_ymin = int(min(row['ymin'], dead_row['ymin']))
                        union_xmax = int(max(row['xmax'], dead_row['xmax']))
                        union_ymax = int(max(row['ymax'], dead_row['ymax']))
                        
                        # Crop this union area from the main image tile
                        crop = image_array[union_ymin:union_ymax, union_xmin:union_xmax]
                        
                        if crop.size == 0:
                            continue

                        # Ask the CropModel for the final decision
                        final_label = self._classify_crop(crop)
                        
                        # Remove the prediction that contradicts the cropmodel's decision
                        if final_label == "Dead":
                            live_rows_to_remove.add(index)
                        elif final_label == "Alive": 
                            dead_rows_to_remove.add(j)
                        
                        # Since we've resolved this live box, move to the next one
                        break
            
            print("\nSuppression complete.")
            print(f"Number of live predictions removed: {len(live_rows_to_remove)}")
            print(f"Number of dead predictions removed: {len(dead_rows_to_remove)}")
        
            # Drop the marked rows after the loops are complete
            livepredictions = livepredictions.drop(list(live_rows_to_remove))
            deadpredictions = deadpredictions.drop(list(dead_rows_to_remove))

        combined_df = pd.concat([livepredictions, deadpredictions], ignore_index=True)
        combined_df = combined_df.dropna(subset=['xmin', 'ymin', 'xmax', 'ymax'])

        if return_imageplot:
            # Create a temporary column for plotting
            plot_df = combined_df.copy()
            plot_df['label'] = plot_df['label'].replace({'Alive': 0, 'Dead': 1})
            figure = plot_predictions(df=plot_df, image=image_array, thickness=thickness)
            if andsave:
                combined_df.to_csv(andsave, index=False)
            return figure
        else:
            if andsave:
                combined_df.to_csv(andsave, index=False)
            return combined_df
        

    def predict_image(self, image_path, supress=True, return_df=False):
        """
        Predicts trees on a single image using separate live and dead models,
        combines the results, and optionally applies suppression logic to handle overlaps.
        """
        live_model = self.livemodel.init()
        dead_model = self.deadmodel.init()

        livepredictions = live_model.predict_image(path=image_path)
        deadpredictions = dead_model.predict_image(path=image_path)

        if livepredictions is None:
            livepredictions = pd.DataFrame(columns=["xmin", "ymin", "xmax", "ymax", "score", "label"])
    
        if deadpredictions is None:
            deadpredictions = pd.DataFrame(columns=["xmin", "ymin", "xmax", "ymax", "score", "label"])

        if supress and not livepredictions.empty and not deadpredictions.empty:
            image_array = cv2.imread(image_path)
            
            live_rows_to_remove = set()
            dead_rows_to_remove = set()

            for index, row in livepredictions.iterrows():
                if index in live_rows_to_remove:
                    continue

                for j, dead_row in deadpredictions.iterrows():
                    if j in dead_rows_to_remove:
                        continue
                    
                    iou = compute_iou(row.values[0:4], dead_row.values[0:4])

                    if iou > 0.5:
                        union_xmin = int(min(row['xmin'], dead_row['xmin']))
                        union_ymin = int(min(row['ymin'], dead_row['ymin']))
                        union_xmax = int(max(row['xmax'], dead_row['xmax']))
                        union_ymax = int(max(row['ymax'], dead_row['ymax']))
                        
                        # Crop this union area from the main image
                        crop = image_array[union_ymin:union_ymax, union_xmin:union_xmax]
                        
                        # Skip if the crop is empty
                        if crop.size == 0:
                            continue

                        final_label = self._classify_crop(crop)
                        
                        # Remove the prediction that contradicts the CropModel's decision
                        if final_label == "Dead":
                            live_rows_to_remove.add(index)
                        else: # final_label is "Alive"
                            dead_rows_to_remove.add(j)
                        
                        # Since we've resolved this live box, move to the next one
                        break 
            
            # Drop the marked rows after the loops are complete
            livepredictions = livepredictions.drop(list(live_rows_to_remove))
            deadpredictions = deadpredictions.drop(list(dead_rows_to_remove))

        # Combine predictions; this works even if one of the DataFrames is now empty
        combined_df = pd.concat([livepredictions, deadpredictions], ignore_index=True)
        
        # Final cleanup and label formatting
        combined_df = combined_df.dropna(subset=['xmin', 'ymin', 'xmax', 'ymax'])
        combined_df['label'] = combined_df['label'].replace({0: 'Alive', 1: 'Dead'})

        if return_df:
            return combined_df
        else:
            # If not returning the DataFrame, proceed with plotting the results
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Create a temporary column for numeric labels for color mapping
            temp_df = combined_df.copy()
            temp_df['label_num'] = temp_df['label'].replace({'Alive': 0, 'Dead': 1})
            
            color_map = {0: (0, 255, 0), 1: (255, 0, 0)} # Green for Alive, Red for Dead

            for _, row in temp_df.iterrows():
                label = row["label_num"]
                color = color_map.get(label, (255, 255, 0)) # Default to yellow if label is unexpected
                cv2.rectangle(
                    image,
                    (int(row["xmin"]), int(row["ymin"])),
                    (int(row["xmax"]), int(row["ymax"])),
                    color=color,
                    thickness=2,
                    lineType=cv2.LINE_AA
                )
            
            plt.imshow(image)
            plt.axis('off')
            plt.show()
      
 
    def evaluate_directory(self, images_dir, ground_truth_path, iou_threshold=0.4):
        """
        Evaluates the combined model performance on a directory of images.
        """
        image_files = glob.glob(f"{images_dir}/*.png")
        
        all_predictions = []
        print(f"Starting prediction for {len(image_files)} images...")
        for image_path in tqdm(image_files):
            predictions_df = self.predict_image(image_path=image_path, supress=True, return_df=True)
            predictions_df["image_path"] = os.path.basename(image_path)
            all_predictions.append(predictions_df)
        
        all_predictions = [df for df in all_predictions if not df.empty]
        if not all_predictions:
            print("No predictions were made. Skipping evaluation.")
            return None
            
        combined_predictions_df = pd.concat(all_predictions, ignore_index=True)
        print(f"\nPrediction complete. Found {len(combined_predictions_df)} total trees.")
        
        # 2. Load the ground truth file
        ground_df = pd.read_csv(ground_truth_path)

        # Create the geometry column from bounding boxes for predictions
        combined_predictions_df['geometry'] = combined_predictions_df.apply(
            lambda row: box(row.xmin, row.ymin, row.xmax, row.ymax), axis=1)

        # Convert the ground truth 'geometry' column from WKT strings to Shapely objects
        # This assumes your CSV already has a 'geometry' column with WKT strings.
        # If not, create it from xmin, ymin, etc., just like for the predictions.
        ground_df['geometry'] = ground_df['geometry'].apply(wkt.loads)
        # --- END FIX ---

        print("Running evaluation...")
        
        # 3. Call evaluate_boxes with your custom predictions and ground truth
        results = evaluate_boxes(
            predictions=combined_predictions_df,
            ground_df=ground_df,
            root_dir=images_dir,
            iou_threshold=iou_threshold
        )
        
        return results

def checkifout(image, box):
    """
    Check if the box is a prediction in the border of a tile (black square)
    """

    black = np.array([0, 0, 0])
    x1, y1, x2, y2 = map(int, box)
    region = image[y1:y2, x1:x2]

    pix = np.all(region <= black, axis=-1)
    black_proportion = np.sum(pix) / pix.size

    if black_proportion > 0.2:
        return True
    else:
        return False

def checksize(image, box):
    """
    Check if a model prediction is false (if too big)    ADD A METRIC THAT TAKES OUT NON UNIFORM BOXES (NOT GOOD SQUARES)

    """

    x1, y1, x2, y2 = map(int, box)
    region = image[y1:y2, x1:x2]

    width = x2 - x1
    height = y2 - y1
    area = width * height

    return area


def checkuneven(image, box):
    """
    Check if false / bad prediction via the shape of the bounding box

    """
    x1, y1, x2, y2 = map(int, box)
    region = image[y1:y2, x1:x2]

    width = x2 - x1
    height = y2 - y1

    if width >= (height * 1.5) or height >= (width * 1.5):
        return True
    else:
        return False


def treelivevalue(image, box):
    # Grey/White scale
    white_threshold_min = np.array([200, 200, 200])
    white_threshold_max = np.array([255, 255, 255])
    light_grey_threshold_min = np.array([150, 150, 150])
    light_grey_threshold_max = np.array([199, 199, 199])
    grey_threshold_min = np.array([100, 100, 100])
    grey_threshold_max = np.array([149, 149, 149])

    # Green scale
    # light_green_threshold_min = np.array([144, 238, 144])
    # light_green_threshold_max = np.array([173, 255, 47])
    # medium_green_threshold_min = np.array([0, 128, 0])
    # medium_green_threshold_max = np.array([34, 139, 34])
    # dark_green_threshold_min = np.array([0, 100, 0])
    # dark_green_threshold_max = np.array([0, 128, 0])

    green_threshold_min = np.array([0, 150, 0])
    green_threshold_max = np.array([70, 255, 255])

    # Full Green = 1.0
    # Full white = 0.0
    # green scale minus (1 - grey scale?)

    # Get box
    x1, y1, x2, y2 = map(int, box)
    region = image[y1:y2, x1:x2]
    # region = region
    avg_color = np.mean(region, axis=(0, 1))

    greenpix = np.all(region >= green_threshold_min, axis=-1) & np.all(region <= green_threshold_max, axis=-1)
    green_proportion = np.sum(greenpix) / greenpix.size

    greypix = np.all(region >= grey_threshold_max, axis=-1) & np.all(region <= white_threshold_max, axis=-1)
    white_grey_proportion = np.sum(greypix) / greypix.size
    print(f"White:{white_grey_proportion}")
    print(f"Green:{green_proportion}")

    # give tree value
    treevalue = (1 - (white_grey_proportion * 1.5))

    # if treevalue < 0:
    #     treevalue = 0   treevalue range from -1 to 1, should find a way to make this between 0 and 1

    return treevalue

    # Add to the csv file/dataframe


def plot_predictions(image, df, color=None, thickness=3):
    """
    This is taken from deepforest, but with my own edit so it will draw two different colors for live/dead boxes
    Returns:
        image: a numpy array with drawn annotations
    """
    if image.shape[0] == 3:
        image = np.rollaxis(image, 0, 3)
    if image.dtype == "float32":
        image = image.astype("uint8")
    image = image.copy()
    if not color:
        color = (255, 165, 0)

    for index, row in df.iterrows():
        if not ptypes.is_numeric_dtype(df.label):
            color = (0, 165, 255) if row["label"] == 'Alive' else (255, 0, 0)
        else:
            color = (0, 165, 255) if row["label"] == 0 else (255, 0, 0)
        cv2.rectangle(image, (int(row["xmin"]), int(row["ymin"])),
                      (int(row["xmax"]), int(row["ymax"])),
                      color=color,
                      thickness=thickness,
                      lineType=cv2.LINE_AA)

    return image

if __name__ == "__main__":
    
    # # # # Base model and base model training # # #
    # m = main.deepforest(config_file=_cfg('livemodelconfig.yml'))
    # m.use_release()
    # m.label_dict = {"Alive": 0}
    # m.numeric_to_label_dict = {v: k for k, v in m.label_dict.items()}
    # # m.model.load_state_dict(torch.load('midatlantic_model2.pth'))

    # csv_file = '~/Desktop/Annotations-local/2026_training/live_train_new.csv'
    # root_dir = os.path.dirname(csv_file)

    # results_dict = m.evaluate(
    #     csv_file=csv_file,
    #     root_dir=root_dir,
    #     iou_threshold=0.4
    # )

    # # print("\n--- Evaluation Complete ---")
    # # # The results dictionary contains metrics like precision and recall
    # box_precision = results_dict["box_precision"]
    # box_recall = results_dict["box_recall"]

    # # print(results_dict)

    # print(f"Base Model Box Precision at IoU > {0.4}: {box_precision:.2f}")
    # print(f"Base Model Box Recall at IoU > {0.4}:    {box_recall:.2f}")


    # # Configure the model for training on your custom data
    # m.config["train"]["csv_file"] = '~/Desktop/Annotations-local/2026_training/live_train_new.csv'
    # m.config["validation"]["csv_file"] = '~/Desktop/Annotations-local/2026_training/live_val_new.csv'
    # m.config["train"]["root_dir"] = os.path.dirname('~/Desktop/Annotations-local/2026_training/live_train_new.csv')
    # m.config["validation"]["root_dir"] = os.path.dirname('~/Desktop/Annotations-local/2026_training/live_val_new.csv')
    # m.config["train"]["epochs"] = 20
    # m.config["batch_size"] = 32


    # m.config["train"]["scheduler"]["type"] = None
    # m.create_trainer()        
    # m.trainer.fit(m)

    # torch.save(m.model.state_dict(), '2026_model_1.pth')
    
    # # 
    # m = main.deepforest(config_file='config/config.yml')

    # m.model.load_state_dict(torch.load('midatlantic_model2.pth'))

    # # Live Model testing # # #
    # m = LiveModel(model='models/2026_livemodel.pth')
    # m = m.init()
    # csv_file = "~/Desktop/Annotations-local/2026_testing/testing_live.csv"
    # # NEVER point savedir at os.path.dirname(csv_file) / root_dir - deepforest saves plotted
    # # images using the original filename, which silently overwrites the source images in place.
    # # This exact mistake corrupted the 2026 testset once already (2026-07-20).
    # plot_dir = os.path.join(os.path.dirname(csv_file), "predicted_plots")
    # os.makedirs(plot_dir, exist_ok=True)
    # predictions = m.predict_file(csv_file=csv_file,
    #                                         root_dir=os.path.dirname(csv_file),
    #                                         savedir='~/Desktop/Annotations-local/Images')

    # results_dict = m.evaluate(
    #     csv_file=csv_file,
    #     root_dir=os.path.dirname(csv_file),
    #     iou_threshold=0.4,
    #     savedir = '~/Desktop/Annotations-local/Images'
    # )
    # print("\n--- Evaluation Complete for Live Model old sites ---")
    # print(results_dict)
    # box_precision = results_dict["box_precision"]
    # box_recall = results_dict["box_recall"]



    # csv_file = "~/Desktop/Annotations-local/2026_annotations/wave_1/26anno_live_newsites.csv"
    # NEVER set savedir to os.path.dirname(csv_file) / root_dir - overwrites source images in place.
    # plot_dir = os.path.join(os.path.dirname(csv_file), "predicted_plots"); os.makedirs(plot_dir, exist_ok=True)
    # predictions = m.predict_file(csv_file=csv_file,
    #                                         root_dir=os.path.dirname(csv_file),
    #                                         savedir=plot_dir)

    # results_dict = m.evaluate(
    #     csv_file=csv_file,
    #     root_dir=os.path.dirname(csv_file),
    #     iou_threshold=0.4,
    #     savedir = plot_dir
    # )
    # print("\n--- Evaluation Complete for Live Model new sites ---")
    # print(results_dict)
    # box_precision = results_dict["box_precision"]
    # box_recall = results_dict["box_recall"]


    # # # # # Dead model testing # # # #
    # m = DeadModel(model='models/2026_deadmodel.pth')
    # m = m.init()

    # csv_file_path = "~/Desktop/Annotations-local/2026_testing/testing_dead.csv"

    # predictions = m.predict_file(csv_file=csv_file_path,
    #                                         root_dir=os.path.dirname(csv_file_path),
    #                                         savedir="~/Desktop/Annotations-local/Images")


    # results_dict = m.evaluate(
    #     csv_file=csv_file_path,
    #     root_dir=os.path.dirname(csv_file_path),
    #     iou_threshold=0.4,
    #     savedir = "~/Desktop/Annotations-local/Images"
    # )
    # print("\n--- Evaluation Complete for Dead Model---")
    # print(results_dict)
    # # # The results dictionary contains metrics like precision and recall
    # box_precision = results_dict["box_precision"]
    # box_recall = results_dict["box_recall"]


    # csv_file_path = "~/Desktop/Annotations-local/2026_annotations/wave_1/26anno_dead_newsites.csv"

    # predictions = m.predict_file(csv_file=csv_file_path,
    #                                         root_dir=os.path.dirname(csv_file_path),
    #                                         savedir=~/Desktop/Annotations-local/testingdata/Images)


    # results_dict = m.evaluate(
    #     csv_file=csv_file_path,
    #     root_dir=os.path.dirname(csv_file_path),
    #     iou_threshold=0.4,
    #     savedir = ~/Desktop/Annotations-local/testingdata/Images
    # )
    # print("\n--- Evaluation Complete for Dead Model new sites ---")
    # print(results_dict)
    # # # The results dictionary contains metrics like precision and recall
    # box_precision = results_dict["box_precision"]
    # box_recall = results_dict["box_recall"]






    # csv_file_path = "~/Desktop/Annotations-local/testingdata/testing_dead.csv"
    # NEVER set savedir to os.path.dirname(csv_file_path) / root_dir - overwrites source images in place.
    # plot_dir = os.path.join(os.path.dirname(csv_file_path), "predicted_plots"); os.makedirs(plot_dir, exist_ok=True)

    # predictions = m.predict_file(csv_file=csv_file_path,
    #                                         root_dir=os.path.dirname(csv_file_path),
    #                                         savedir=plot_dir)


    # results_dict = m.evaluate(
    #     csv_file=csv_file_path,
    #     root_dir=os.path.dirname(csv_file_path),
    #     iou_threshold=0.4,
    #     savedir = plot_dir
    # )
    # print("\n--- Evaluation Complete for Dead Model new sites ---")
    # print(results_dict)
    # # # The results dictionary contains metrics like precision and recall
    # box_precision = results_dict["box_precision"]
    # box_recall = results_dict["box_recall"]

    # m.config["batch_size"] = 1

    # predictions = m.predict_file(csv_file=csv_file,
    #                                         root_dir=root_dir,
    #                                         savedir='data/traintest')

    # results_dict = m.evaluate(
    #     csv_file=csv_file,
    #     root_dir=root_dir,
    #     iou_threshold=0.4,
    #     savedir = 'data/traintest'
    # )

    # print("\n--- Evaluation Complete ---")
    # print(results_dict)
    # The results dictionary contains metrics like precision and recall
    # box_precision = results_dict["box_precision"]
    # box_recall = results_dict["box_recall"] 
    # # # print(results_dict["results"])

    # print(f"Fine-tuned Model Box Precision at IoU > {0.4}: {box_precision:.2f}")
    # print(f"Fine-tuned Model Box Recall at IoU > {0.4}:    {box_recall:.2f}")



    # Example single model loading
    # model = LiveModel(model='models/livemodel0.pth')    # live/dead model example
    # model = model.init() # To return a deepforest model

    # image = model.predict_tile(raster_path='~/Desktop/Annolog/Phase3anno/Negativesamplelive.png',
    #                            return_plot=True,
    #                            patch_size=1000,
    #                            color = (255, 165, 0))
    # plt.imshow(image)
    # plt.show()

    # python Treedetect/main.py train --modeltype "live" --csv_file "~/Desktop/Annotations-local/trainingdata/training_live.csv" --val_file "~/Desktop/Annotations-local/trainingdata/validation_live.csv"


    


    # # # # Run batch of tiles # # #
    my_model = MortalityPrediction(livemodel='models/2026_livemodel.pth', 
                                   deadmodel='models/2026_deadmodel.pth', 
                                   cropmodel='models/cropmodel.ckpt') 

    tile_paths = [
    #      '~/Desktop/Geospatial/Tiles/Brownsville/pc_2026_ref.tif',
    #      '~/Desktop/Geospatial/Tiles/Monie_Bay/mb_2026_ref.tif',
    #      '~/Desktop/Geospatial/Tiles/Money_Stump/ms_26_ref.tif',
    #      '~/Desktop/Geospatial/Tiles/Milford_Neck/mn_26_ref.tif'
    #      '~/Desktop/Geospatial/Tiles/Goodwin_Island/gi_2026_ref.tif',
           '~/Desktop/Geospatial/Tiles/Deal_Island/di_26_composite.tif',
    #      '~/Desktop/Geospatial/Tiles/Pocomoke/po_26_ref.tif'
    ]

    # for tile_path in tile_paths:
    #     tile_name = os.path.splitext(os.path.basename(tile_path))[0]
    #     save_path = os.path.join("~/Desktop/Geospatial/2026_data", f"{tile_name}_predictions.csv")
    #     print(f"Processing tile: {tile_path}")
    #     print(f"Predictions will be saved to: {save_path}")

        # save_path = "~/Desktop/Winter_PC/jan2026_predictions.csv"
        # my_model.predict(tile_path="~/Desktop/Winter_PC/PC_01_2026_Refrenced.tif", 
                        #  return_imageplot=False, 
                        #  supress=True, 
                        #  andsave=save_path)

        # output_df = c.geo_convert(
        #     image_path=tile_path,
        #     csv_file=save_path,
        # )

    #     output_csv = save_path.replace('.csv', '_geospatial.csv')
    #     output_df.to_csv(output_csv, index=False)

        
    #     output_path = "~/Desktop/Geospatial/2026shp/" + os.path.basename(tile_path).replace('.tif', '_predictions.shp')

    #     csvannotoshp(df=output_df,
    #                 output_path=output_path)
    


    # convert shapefile back to csv
    # shp = '~/Desktop/Geospatial/2026shp/di_26_composite_predictions.shp'
    # file = gpd.read_file(shp)
    # output_csv = f'~/Desktop/Geospatial/2026_data/{os.path.basename(shp).replace(".shp", "_clean.csv")}'
    # file.to_csv(output_csv, index=False) 



    pass









    


# figure = my_model.predict(
#     tile_path=tile_path,
#     return_imageplot=True,
#     supress=True,
#     thickness=3,
#     andsave='~/Desktop/Geospatial/predictions_test.csv'
# )
# plt.imshow(figure)
# plt.show()

# 2. Call the new correction function
# It handles everything: prediction, conversion, and matching.
  
# 3. Save the final, corrected GeoDataFrame
# The returned object is a GeoDataFrame, so you can save it to any geospatial format
# or drop the 'geometry' column if you just want a CSV.

# pixel_df = my_model.predict(tile_path=tile_path,
#                             return_imageplot=False,
#                             supress=True)


