import glob
import os
import time
from importlib.resources import files as _files

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pandas.api.types as ptypes
import torch
from albumentations.pytorch import ToTensorV2
from deepforest import main
from deepforest.evaluate import evaluate_boxes
from deepforest.model import CropModel
from PIL import Image
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from shapely import wkt
from shapely.geometry import box
from torchvision import transforms
from tqdm import tqdm

from .utils import alphabandconvert, patch_size_from_raster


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


def _deepforest(**kwargs):
    """A DeepForest model with Treedetect's training augmentation and no default logger.

    The augmentation is passed through DeepForest's ``transforms`` argument rather than by replacing
    ``deepforest.dataset.get_transform``, which would change every DeepForest model in the process. The trainer
    DeepForest builds for prediction gets ``logger=False``, so predicting writes no lightning_logs/ into the
    working directory; ``train`` replaces it with a trainer that logs to <output_dir>/logs."""
    m = main.deepforest(transforms=get_transform, **kwargs)
    m.create_trainer(logger=False)
    return m




def _cfg(name):
    """Absolute path to a DeepForest config shipped inside the package (Treedetect/config/), from any cwd."""
    return str(_files("Treedetect").joinpath("config", name))


def _set_training_data(config, csv_annotations, validation_path=None):
    """Point a DeepForest config at the training CSV and, when given, the validation CSV.

    Images are read from each CSV's own folder (root_dir). Without a validation CSV the validation
    entries are left empty, so DeepForest skips validation."""
    config["train"]["csv_file"] = csv_annotations
    config["train"]["root_dir"] = os.path.dirname(csv_annotations)
    if validation_path:
        config["validation"]["csv_file"] = validation_path
        config["validation"]["root_dir"] = os.path.dirname(validation_path)


def _training_callbacks(models_dir, run_name, patience, validate):
    """Keep the best checkpoint by validation map_50 and stop early when it stalls.

    Both need the map_50 that only validation logs, so without a validation CSV training runs for
    max_epochs with no callbacks (EarlyStopping would otherwise raise when the metric is missing)."""
    if not validate:
        return None, []
    checkpoint = ModelCheckpoint(monitor="map_50", dirpath=models_dir, filename=f"{run_name}-best",
                                 save_top_k=1, mode="max")
    return checkpoint, [checkpoint, EarlyStopping(monitor="map_50", patience=patience, mode="max")]


class LiveModel:

    def __init__(self,
                 model=None,
                 workers=0):
        """
        Live model for live tree prediction, based on deepforest model with some additional training
        """

        self.workers = workers
        label_dict = {"Alive": 0}

        if model:
            m = _deepforest(config_file=_cfg('livemodelconfig.yml'))
            m.model.load_state_dict(torch.load(model, map_location=torch.device("cpu")))
            m.label_dict = label_dict
            m.numeric_to_label_dict = {v: k for k, v in label_dict.items()}
            self.model = m
            print(f"using model provided:{model}")

        else:
            m = _deepforest(config_file=_cfg('livemodelconfig.yml'))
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
              csv_annotations,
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

        Writes <output_dir>/models/<run_name>-final.pth and, with a validation CSV, <run_name>-best.pth.

        Returns:
            Path of the best checkpoint (.ckpt) by validation map_50, or "" without validation.
        """

        _set_training_data(self.model.config, csv_annotations, validation_path)

        self.model.config["batch_size"] = trainingparameters["batch_size"]
        self.model.config["workers"] = self.workers

        models_dir = os.path.join(output_dir, "models")
        logs_dir = os.path.join(output_dir, "logs")
        os.makedirs(models_dir, exist_ok=True)

        csv_logger = CSVLogger(save_dir=logs_dir, name=f"{run_name}_training_run")
        checkpoint_callback, callbacks = _training_callbacks(models_dir, run_name, patience, bool(validation_path))

        self.model.create_trainer(
            logger=csv_logger,
            callbacks=callbacks,
            max_epochs=max_epochs
        )

        start_time = time.time()
        self.model.trainer.fit(self.model)
        
        print(f"--- Training complete in {(time.time() - start_time):.2f} seconds ---")

        # --- 4. Return the Path to the BEST Model ---
        # ModelCheckpoint knows the path to the best saved model
        best_model_path = checkpoint_callback.best_model_path if checkpoint_callback else ""
        print(f"The best model was automatically saved at: {best_model_path}")

        if best_model_path:
            best_model = main.deepforest.load_from_checkpoint(best_model_path)
            torch.save(best_model.model.state_dict(), os.path.join(models_dir, f"{run_name}-best.pth"))  # weights from the map_50-best epoch
        else:
            print(f"No best checkpoint (needs a validation_path, and map_50 > 0); only {run_name}-final.pth is written.")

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
        for count, result in enumerate(results, start=1):
            print(f"recall {count}: {result['box_recall']}")
            print(f"precision {count}: {result['box_precision']}")
            recall_sum += result["box_recall"]
            precision_sum += result["box_precision"]

        print(f"box recall avg: {recall_sum / (len(results))}")
        print(f"box precision avg: {precision_sum / (len(results))}")

        return {"box_recall": recall_sum / len(results), "box_precision": precision_sum / len(results)}


class DeadModel:

    def __init__(self,
                 model=None,
                 workers=0):
        """
        Dead model for Dead tree prediction, based on deepforest backbone with additional training
        """

        self.workers = workers
        label_dict = {"Dead": 0}

        if model:
            self.model = _deepforest(label_dict={"Dead": 0}, config_file=_cfg('deadmodelconfig.yml'))
            self.model.model.load_state_dict(torch.load(model, map_location=torch.device("cpu")))
            print(f"using model provided:{model}")

        else:
            # Inatialize Deepforest model ( the model that you will modify its regression head )
            deepforest_release_model = _deepforest()
            deepforest_release_model.use_release()

            deadmodel = _deepforest(config_file=_cfg('deadmodelconfig.yml'))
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
        The underlying DeepForest model (also available as ``.model``).
        """
        return self.model

    def seemodel(self):
        print(self.model)

    def train(self,
              csv_annotations,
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
                deployment threshold (deadmodelconfig.yml ships 0.3, tuned for a converged model).
                The classification head is warm-started from the release model, but still needs
                fine-tuning to separate "dead" from "alive" - confidence can sit below 0.3 early
                on, and map_50 (what EarlyStopping/ModelCheckpoint watch) would read 0 the whole
                time. The config's threshold is restored after training for deployment use.
            patience: epochs to wait for map_50 improvement before stopping. map_50 is all-or-
                nothing (0 until the model lands a correct detection above train_score_thresh at
                all), so on a small dataset it can legitimately stay at 0 for a while even as the
                underlying classification loss is dropping normally - too-low patience stops
                training before it ever gets a chance to cross that line.

            Writes <output_dir>/models/<run_name>-final.pth and, with a validation CSV, <run_name>-best.pth.
            Returns: path of the best checkpoint (.ckpt) by validation map_50, or "" without validation.
        """

        # train model on csv
        _set_training_data(self.model.config, csv_annotations, validation_path)
        self.model.config["train"]["fast_dev_run"] = False
        self.model.config["batch_size"] = trainingparameters["batch_size"]
        self.model.config["train"]['epochs'] = trainingparameters["epochs"]
        self.model.config["workers"] = self.workers

        deployment_score_thresh = self.model.model.score_thresh
        self.model.model.score_thresh = train_score_thresh

        if validation_path:
            self.model.config["validation"]["val_accuracy_interval"] = 1

        models_dir = os.path.join(output_dir, "models")
        logs_dir = os.path.join(output_dir, "logs")
        os.makedirs(models_dir, exist_ok=True)

        csv_logger = CSVLogger(save_dir=logs_dir, name=f"{run_name}_training_run")
        checkpoint_callback, callbacks = _training_callbacks(models_dir, run_name, patience, bool(validation_path))

        start_time = time.time()
        # a high max_epochs; with a validation CSV, EarlyStopping finds the stopping point
        self.model.create_trainer(
            logger=csv_logger,
            callbacks=callbacks,
            max_epochs=max_epochs
        )

        self.model.trainer.fit(self.model)

        print(f"--- Training complete in {(time.time() - start_time):.2f} seconds ---")

        self.model.model.score_thresh = deployment_score_thresh

        best_model_path = checkpoint_callback.best_model_path if checkpoint_callback else ""
        print(f"The best model was automatically saved at: {best_model_path}")

        if best_model_path:
            best_model = main.deepforest.load_from_checkpoint(best_model_path)
            torch.save(best_model.model.state_dict(), os.path.join(models_dir, f"{run_name}-best.pth"))  # weights from the map_50-best epoch
        else:
            print(f"No best checkpoint (needs a validation_path, and map_50 > 0); only {run_name}-final.pth is written.")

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
        for count, result in enumerate(results, start=1):

            print(f"recall {count}: {result['box_recall']}")
            print(f"precision {count}: {result['box_precision']}")
            recall_sum += result["box_recall"]
            precision_sum += result["box_precision"]

        print(f"box recall avg: {recall_sum / (len(results))}")
        print(f"box precision avg: {precision_sum / (len(results))}")

        return {"box_recall": recall_sum / len(results), "box_precision": precision_sum / len(results)}


def _iou_one_to_many(box, boxes):
    """IoU of one (xmin, ymin, xmax, ymax) box against an (n, 4) array; same formula as geometry.compute_iou."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


def resolve_overlaps(live, dead, image, classify, iou_threshold=0.5):
    """Resolve live/dead detector disagreements with a crop classifier.

    For each live box in order, the first dead box (in order, not already dropped) overlapping it with
    IoU > ``iou_threshold`` is taken; the union of the two boxes is cropped from ``image`` (RGB, HxWx3) and
    ``classify(crop)`` returns "Alive" or "Dead"; the box of the losing class is dropped and the live box is
    done (one decision per live box). An empty crop is skipped and the next overlapping dead box is tried.

    Vectorised (one IoU pass per live box) but decision-for-decision identical to the original pairwise loop.

    Returns:
        (live_kept, dead_kept, n_decisions): the two frames with the losing rows dropped, and the number of
        classifier decisions made.
    """
    if live.empty or dead.empty:
        return live, dead, 0
    live_boxes = live[['xmin', 'ymin', 'xmax', 'ymax']].to_numpy(dtype=float)
    dead_boxes = dead[['xmin', 'ymin', 'xmax', 'ymax']].to_numpy(dtype=float)
    dead_index = dead.index.to_numpy()
    dead_alive = np.ones(len(dead), dtype=bool)        # dead boxes still standing
    drop_live, drop_dead, n_decisions = set(), set(), 0
    for k, i in enumerate(live.index):
        overlapping = np.nonzero((_iou_one_to_many(live_boxes[k], dead_boxes) > iou_threshold) & dead_alive)[0]
        for j in overlapping:
            x0 = int(min(live_boxes[k][0], dead_boxes[j][0]))
            y0 = int(min(live_boxes[k][1], dead_boxes[j][1]))
            x1 = int(max(live_boxes[k][2], dead_boxes[j][2]))
            y1 = int(max(live_boxes[k][3], dead_boxes[j][3]))
            crop = image[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            n_decisions += 1
            if classify(crop) == "Dead":
                drop_live.add(i)
            else:
                drop_dead.add(dead_index[j])
                dead_alive[j] = False
            break
    return live.drop(list(drop_live)), dead.drop(list(drop_dead)), n_decisions


class MortalityPrediction:

    def __init__(self,
                 livemodel=None,
                 deadmodel=None,
                 cropmodel=None,
                 workers=0):
        """
        Live and dead detectors plus the crop classifier that settles their overlaps.

        args:
            livemodel: path to the live-crown detector (.pth); None downloads the published 2026 model
            deadmodel: path to the standing-dead detector (.pth); None downloads the published 2026 model
            cropmodel: path to the alive/dead crop classifier (.ckpt); None downloads the published one
            workers: dataloader workers for prediction (0 = main process)

        The published weights are on Hugging Face (``Treedetect.weights``; DOI 10.57967/hf/12385).
        """
        from .weights import download
        livemodel = livemodel or download("live")
        deadmodel = deadmodel or download("dead")
        cropmodel = cropmodel or download("crop")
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
            crop_image (np.array): the crop as an RGB array (HxWx3), as read by PIL / alphabandconvert.
                The classifier was trained on RGB crops; callers that read with OpenCV must convert
                from BGR first. (Before 2026-10 this method swapped channels itself, so RGB input
                reached the classifier as BGR.)

        Returns:
            str: The predicted label ("Alive" or "Dead").
        """
        tensor = self.crop_transform(Image.fromarray(crop_image)).unsqueeze(0).to(self.device)

        # Get prediction
        with torch.no_grad():
            outputs = self.crop_model(tensor)
            _, preds = torch.max(outputs, 1)
            prediction_index = preds.cpu().numpy()[0]
        
        # Convert index back to the string label
        return self.numeric_to_label_dict[prediction_index]
    
    def predict(self,
                tile_path,
                return_imageplot=False,
                supress=True,
                thickness=3,
                andsave=None):
        """
        Detect live and standing-dead crowns on an orthomosaic tile.

        Both detectors run over 50 m patches (the patch size in pixels comes from the raster's ground sampling
        distance). Where a live and a dead box overlap with IoU > 0.5, the crop classifier decides which one stays
        (see ``resolve_overlaps``).

        args:
            tile_path: path to the orthomosaic (GeoTIFF or image; an alpha band is dropped)
            return_imageplot: return an RGB array with the boxes drawn instead of the DataFrame
            supress: resolve live/dead overlaps with the crop classifier (default True); False keeps both boxes
            thickness: box line width, in pixels, for the drawn image
            andsave: optional CSV path to also write the predictions to

        returns:
            DataFrame with one row per crown: xmin, ymin, xmax, ymax (pixels), label (Alive/Dead), score;
            or the annotated image when return_imageplot is True.
        """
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

        if supress:
            n_live, n_dead = len(livepredictions), len(deadpredictions)
            livepredictions, deadpredictions, n_decisions = resolve_overlaps(
                livepredictions, deadpredictions, image_array, self._classify_crop)
            print(f"Suppression: {n_decisions} overlaps resolved by the CropModel; "
                  f"{n_live - len(livepredictions)} live and {n_dead - len(deadpredictions)} dead predictions removed")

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
            image_array = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)   # the classifier takes RGB
            livepredictions, deadpredictions, _ = resolve_overlaps(
                livepredictions, deadpredictions, image_array, self._classify_crop)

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

    return black_proportion > 0.2

def checksize(image, box):
    """
    Check if a model prediction is false (if too big).

    """

    x1, y1, x2, y2 = map(int, box)
    image[y1:y2, x1:x2]

    width = x2 - x1
    height = y2 - y1
    area = width * height

    return area


def checkuneven(image, box):
    """
    Check if false / bad prediction via the shape of the bounding box

    """
    x1, y1, x2, y2 = map(int, box)
    image[y1:y2, x1:x2]

    width = x2 - x1
    height = y2 - y1

    return bool(width >= height * 1.5 or height >= width * 1.5)


def treelivevalue(image, box):
    # Grey/White scale
    np.array([200, 200, 200])
    white_threshold_max = np.array([255, 255, 255])
    np.array([150, 150, 150])
    np.array([199, 199, 199])
    np.array([100, 100, 100])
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
    np.mean(region, axis=(0, 1))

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
