import pandas as pd
from deepforest import model
from deepforest import main as m
from deepforest.model import CropModel
import matplotlib.pyplot as plt
import cv2
import os
from sklearn.model_selection import train_test_split
import numpy as np
from tqdm import tqdm
import torch
from torchvision import transforms
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
# # # # Crop Model Basic Usage # # # #


# df = pd.read_csv()
# crop_model = model.CropModel(num_classes=2)
# # Or set up the crop model or load weights model.CropModel.load_from_checkpoint(<path>)

# m.create_trainer()
# result = m.predict_tile(path="~/Desktop/Annotations-local/testingdata/Monie_2025_5.png", crop_model=crop_model)



def create_crop_dataset(annotations_csv, images_dir, output_dir, val_split_size=0):
    """
    Creates a dataset of cropped images from ground truth annotations using
    a robust train/validation split based on source images.

    Args:
        annotations_csv (str): Path to the CSV with annotations.
        images_dir (str): Path to the directory containing the full-size images.
        output_dir (str): Path to save the structured dataset.
        val_split_size (float): The proportion of source images to use for the validation set.
    """
    df = pd.read_csv(annotations_csv)
    print(f"Loaded {len(df)} annotations from {df['image_path'].nunique()} unique images.")

    # --- Improved Train/Validation Split ---
    # Get a list of unique source image filenames
    unique_images = df['image_path'].unique()

    # Split the list of filenames into training and validation sets
    train_images, val_images = train_test_split(unique_images, test_size=val_split_size, random_state=42)
    
    print(f"Splitting data: {len(train_images)} images for training, {len(val_images)} for validation.")
    
    # Create a dictionary to easily look up which set an image belongs to
    split_map = {image: 'train' for image in train_images}
    split_map.update({image: 'val' for image in val_images})
    # --- End of Improved Split Logic ---

    # Create the necessary directory structure
    for split in ['train', 'val']:
        for label in df['label'].unique():
            path = os.path.join(output_dir, split, str(label)) # Use str(label) for safety
            os.makedirs(path, exist_ok=True)

    print("Cropping images and building dataset...")
    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        try:
            image_filename = row['image_path']
            image_path = os.path.join(images_dir, image_filename)
            
            # Check if the image file exists before proceeding
            if not os.path.exists(image_path):
                print(f"Warning: Image file not found at {image_path}. Skipping row {index}.")
                continue
            
            image = cv2.imread(image_path)
            
            # Determine if this crop belongs to the train or val set
            split = split_map[image_filename]

            xmin, ymin, xmax, ymax = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
            label = row['label']

            # Crop the tree from the main image
            crop = image[ymin:ymax, xmin:xmax]
            
            if crop.size == 0:
                print(f"Warning: Created an empty crop for row {index} at image {image_filename}. Skipping.")
                continue

            # Save the cropped image to the correct folder
            save_path = os.path.join(output_dir, split, str(label), f"{os.path.splitext(image_filename)[0]}_{index}.png")
            cv2.imwrite(save_path, crop)

        except Exception as e:
            print(f"Could not process row {index} for image {image_filename}: {e}")
            
    print("\nCrop dataset created successfully.")

def create_test_crops(annotations_csv, images_dir, output_dir):
    """
    Creates a dataset of cropped images from a separate test set of annotations.

    Args:
        annotations_csv (str): Path to the CSV with test annotations.
        images_dir (str): Path to the directory containing the full-size test images.
        output_dir (str): Path to save the structured test crops (e.g., 'test_crops/').
    """
    df = pd.read_csv(annotations_csv)
    print(f"Loaded {len(df)} annotations for the test set.")

    # Create the necessary directory structure (e.g., test_crops/test/Alive, test_crops/test/Dead)
    for label in df['label'].unique():
        path = os.path.join(output_dir, "test", str(label))
        os.makedirs(path, exist_ok=True)

    print("Cropping test images...")
    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        try:
            image_path = os.path.join(images_dir, row['image_path'])
            image = cv2.imread(image_path)
            
            xmin, ymin, xmax, ymax = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
            label = row['label']

            # Crop the tree from the main image
            crop = image[ymin:ymax, xmin:xmax]
            
            # Save the cropped image to the correct folder
            save_path = os.path.join(output_dir, "test", str(label), f"{os.path.splitext(row['image_path'])[0]}_{index}.png")
            cv2.imwrite(save_path, crop)

        except Exception as e:
            print(f"Could not process row {index} for image {row['image_path']}: {e}")
            
    print("\nTest crop dataset created successfully.")


def evaluate_on_test_set(model_path, test_data_dir):
    """
    Loads a trained DeepForest CropModel from a checkpoint and evaluates it
    on a separate test set.

    Args:
        model_path (str): Path to the saved .ckpt model file.
        test_data_dir (str): Path to the root of the test data (e.g., 'test_crops/').
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. Load the Trained Model from Checkpoint ---
    model = CropModel.load_from_checkpoint(checkpoint_path=model_path, num_classes=2, strict=False)  
    model = model.to(device)
    model.eval() # Set the model to evaluation mode (disables dropout, etc.)
    print(f"Successfully loaded model from {model_path}")

    # --- 2. Load the Test Data ---
    # Same transforms as DeepForest crop model uses, during training it adds horizontal flip but we ommit this for evaluation
    test_transforms = transforms.Compose([ 
        transforms.Resize([224, 224]),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_dataset = datasets.ImageFolder(root=test_data_dir, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    class_names = test_dataset.classes
    print(f"Loaded {len(test_dataset)} images from the test set. Classes: {class_names}")

    # --- 3. Get Predictions for the Test Set ---
    all_preds = []
    all_labels = []
    with torch.no_grad(): # Disable gradient calculations for speed
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            
            # The model's forward pass gives us the raw outputs (logits)
            outputs = model(inputs)
            
            # We get the final prediction by finding the class with the highest score
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # --- 4. Calculate and Display Final Metrics ---
    print("\n--- Final Test Set Performance ---")
    
    # Overall Accuracy
    overall_accuracy = accuracy_score(all_labels, all_preds)
    print(f"Overall Accuracy: {overall_accuracy:.4f}")

    # Detailed Report: Per-Class Accuracy (Recall), Precision, F1-Score
    print("\nClassification Report:")
    # We convert the scikit-learn report to a pandas DataFrame for nice printing
    report_df = pd.DataFrame(classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)).transpose()
    print(report_df)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Final Test Set Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()


# create_crop_dataset(
#         annotations_csv="~/Desktop/Annotations-local/trainingdata/training.csv",
#         images_dir="~/Desktop/Annotations-local/trainingdata",
#         output_dir="~/Desktop/Annotations-local/cropmodel")

# create_test_crops(
#         annotations_csv="~/Desktop/Annotations-local/testingdata/testing.csv",
#         images_dir="~/Desktop/Annotations-local/testingdata",
#         output_dir="~/Desktop/Annotations-local/testingdata/test_crops/"
#     )

evaluate_on_test_set(
        model_path="models/cropmodel.ckpt", 
        # This path should point to the folder containing the 'Alive' and 'Dead' subfolders for your test set
        test_data_dir="~/Desktop/Annotations-local/testingdata/test_crops/test" 
    )


# num_alive = len(os.listdir("~/Desktop/Annotations-local/cropmodel/train/Alive"))
# num_dead = len(os.listdir("~/Desktop/Annotations-local/cropmodel/train/Dead"))

# # Calculate weights
# weight_for_alive = (num_alive + num_dead) / (2.0 * num_alive)
# weight_for_dead = (num_alive + num_dead) / (2.0 * num_dead)

# # Convert to a tensor
# class_weights = torch.tensor([weight_for_alive, weight_for_dead], dtype=torch.float32).to(device)

# self.criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

# train_dir = "~/Desktop/Annotations-local/cropmodel/train" # Make sure this path is correct

# 1. Count the number of training samples for each class
# num_alive = len(os.listdir(os.path.join(train_dir, "Alive")))
# num_dead = len(os.listdir(os.path.join(train_dir, "Dead")))
# total = num_alive + num_dead

# print(f"Found {num_alive} 'Alive' samples and {num_dead} 'Dead' samples.")

# # 2. Calculate the weight for each class
# # The formula gives a higher weight to the smaller class
# weight_for_alive = total / (2.0 * num_alive)
# weight_for_dead = total / (2.0 * num_dead)

# class_weights = torch.tensor([weight_for_alive, weight_for_dead], dtype=torch.float32)

# # Initialize the CropModel. By default, this uses a ResNet-18 backbone
# # pre-trained on ImageNet, which is a great starting point for transfer learning.
# crop_model = CropModel(num_classes=2)

# # Replace the model's default transform generation with our custom one
# # crop_model.get_transform = get_custom_transforms
# # 'criterion' is the standard name for the loss function attribute in PyTorch Lightning.
# crop_model.criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
# print("Successfully replaced the model's loss function with a weighted version.")

# Override the default optimizer to use Adam
# def configure_optimizers():
#     optimizer = torch.optim.Adam(crop_model.parameters(), lr=1e-3)
#     return optimizer

# crop_model.configure_optimizers = configure_optimizers
# print("Successfully set the optimizer to Adam.")


# crop_model.create_trainer(
#     max_epochs=15,
#     accelerator="gpu",
#     devices=1
# )

# # Specify the batch size when loading data
# crop_model.load_from_disk(
#     train_dir="~/Desktop/Annotations-local/cropmodel/train",
#     val_dir="~/Desktop/Annotations-local/cropmodel/val",
# )

# crop_model.trainer.fit(crop_model)
# crop_model.trainer.validate(crop_model)

# crop_model.trainer.save_checkpoint("models/cropmodel.ckpt")



# # # Loading and using the crop model # # #

# cropmodel = CropModel.load_from_checkpoint("models/cropmodel.ckpt")
# Then we can use on individual cases

# boxes = df[['xmin', 'ymin', 'xmax', 'ymax']].values.tolist()
# image_path = os.path.join(os.path.dirname(get_data("SOAP_061.png")), df["image_path"].iloc[0])
# crop_model.write_crops(boxes=boxes, labels=df.label.values, image_path=image_path, savedir=tmpdir)
