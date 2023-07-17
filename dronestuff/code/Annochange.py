from deepforest import utilities, preprocess
import pandas as pd
import cv2
import tempfile
import rasterio
import csv
from PIL import Image
import os
import csv
from PIL import Image


def extract_bounds_from_csv(csv_file):
    """
    Extract box bounds from a CSV file.

    Args:
        csv_file (str): Path to the CSV file.

    Returns:
        list of tuples: List of (x, y) coordinates.
    """
    coordinates = []
    with open(csv_file, 'r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip the header row
        for row in reader:
            x_min = float(row[1]) 
            y_min = float(row[2])
            x_max = float(row[3])
            y_max = float(row[4]) 
            # coordinates.append((x_min, y_min, x_max, y_max))
            bounds_tuple = (x_min, y_min, x_max, y_max)
            coordinates.append(bounds_tuple)
    return bounds_tuple

# csvfile = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2box.csv")
# list = extract_bounds_from_csv(csvfile)

# print(list)


def split_csv_image(csv_file, output_directory, crop_size):
    with open(csv_file, 'r') as file:
        reader = csv.reader(file)
        next(reader)

        for row in reader:
            image_path = str((os.path.dirname(csv_file)) + '/' + (row[0]))  # Assuming image path is in the first column
            annotations = row[1:]  # Assuming annotations start from the second column
            
            # Load image
            image = Image.open(image_path)
            image_width, image_height = image.size
            
            # Calculate number of crops
            num_cols = image_width // crop_size
            num_rows = image_height // crop_size
            
            crop_annotations = {}

            # iterate over crops
            for col in range(num_cols):
                for row in range(num_rows):
                    left = col * crop_size
                    top = row * crop_size
                    right = left + crop_size
                    bottom = top + crop_size
                    
                    crop = image.crop((left, top, right, bottom))
                    crop.save(f"{output_directory}/{row[0]}_{col}_{row}.jpg")  # Save crop as a new image
                    
                    crop_key = f"{col}_{row}"
                    crop_annotations[crop_key] = []
                    
                    new_x_min = int(x_min) - left
                    new_ymin = int(y_min) - top



                    
                    # Save annotations to a new CSV file if required
                    new_annotations = [image_path] + [annotation for annotation in annotations]  # Copy existing annotations and prepend image path
                    
                    # Save the new annotations to a CSV file
                    with open(f"{output_directory}/{row[0]}_{col}_{row}.csv", 'w', newline='') as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerow(new_annotations)

#  for row in reader:
#             x = float((float(row[3])+float(row[1]))/2)  # Extract average x coordinate from fourth and second colums
#             y = float((float(row[4])+float(row[2]))/2)  # Extract average y coordinate fifth and third colums
#             coordinates.append((x, y))



# csvfile = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2box.csv")
# image_path = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2.JPG")
# overlap = 0.10  # No overlap between tiles
# dir = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv")


# split_csv_image(csvfile, dir, 400)



# Constants
crop_size = 400




# csvfile = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2box.csv")
# image_path = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2.JPG")
# overlap = 0.10  # No overlap between tiles
# dir = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv")

# split_csv_image(csvfile,dir,dir,crop_size)



# tmpdir = tempfile.gettempdir()
# annotations.to_csv("{}/example.csv".format(tmpdir), index=False)
# newannotations = preprocess.split_raster(path_to_raster=image_path,
#                                          annotations_file=csv,
#                                          patch_size=400,
#                                          patch_overlap=0.10,
#                                          base_dir=".",
#                                          allow_empty=True)
# src = rasterio.open(image_path)



# preprocess.split_raster(annotations_file="/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2box.csv",
#                         path_to_raster="/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2.JPG",
#                         # numpy_image="",
#                         base_dir=".",
#                         patch_size=400,
#                         patch_overlap=0.10,
#                         allow_empty=True)


                    