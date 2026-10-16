import os

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from deepforest.model import CropModel
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# # # # Crop Model Basic Usage # # # #


# df = pd.read_csv()
# crop_model = model.CropModel(num_classes=2)
# # Or set up the crop model or load weights model.CropModel.load_from_checkpoint(<path>)

# m.create_trainer()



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
    split_map = dict.fromkeys(train_images, 'train')
    split_map.update(dict.fromkeys(val_images, 'val'))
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
        for batch, labels in test_loader:
            inputs = batch.to(device)
            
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
