import csv
from PIL import Image
import os
import Annochange

# def split_csv_image(csv_file, output_directory, crop_size):
#     with open(csv_file, 'r') as file:
#         reader = csv.reader(file)
#         next(reader)

#         for row in reader:
#             image_filename = row[0]  # Assuming image filename is in the first column
#             image_path = os.path.join(os.path.dirname(csv_file), image_filename)
#             annotations = row[1:]  # Assuming annotations start from the second column
            
#             # Load image
#             image = Image.open(image_path)
#             image_width, image_height = image.size
            
#             # Calculate number of crops
#             num_cols = image_width // crop_size
#             num_rows = image_height // crop_size
            
#             crop_annotations = {}

#             # Iterate over crops
#             for col in range(num_cols):
#                 for row_num in range(num_rows):
#                     left = col * crop_size
#                     top = row_num * crop_size
#                     right = left + crop_size
#                     bottom = top + crop_size
                    
#                     crop = image.crop((left, top, right, bottom))
#                     crop.save(os.path.join(output_directory, f"{image_filename}_{col}_{row_num}.jpg"))  # Save crop as a new image
                    
#                     crop_key = f"{col}_{row_num}"
#                     crop_annotations[crop_key] = []
                    
#                     # Iterate over annotations
#                     for annotation in annotations:
#                         # Extract the original coordinates
#                         thecoords = Annochange.extract_bounds_from_csv(csv_file)
#                         for i, thecoord in enumerate(thecoords):
#                             x_min, y_min, x_max, y_max = thecoord

                        



#                         # Calculate the new coordinates relative to the crop
#                         new_x_min = max(int(x_min) - left, 0)
#                         new_y_min = max(int(y_min) - top, 0)
#                         new_x_max = min(int(x_max) - left, crop_size)
#                         new_y_max = min(int(y_max) - top, crop_size)
                        
#                         # Check if the annotation is still within the crop boundaries
#                         if new_x_min < new_x_max and new_y_min < new_y_max:
#                             # Construct the updated annotation string
#                             updated_annotation = f"{new_x_min},{new_y_min},{new_x_max},{new_y_max},{label}"
#                             crop_annotations[crop_key].append(updated_annotation)
            
#             # Save annotations to CSV files
#             for crop_key, annotations in crop_annotations.items():
#                 crop_csv_filename = f"{image_filename}_{crop_key}.csv"
#                 crop_csv_path = os.path.join(output_directory, crop_csv_filename)
#                 with open(crop_csv_path, 'w', newline='') as crop_csv_file:
#                     writer = csv.writer(crop_csv_file)
#                     for annotation in annotations:
#                         writer.writerow([annotation])


def split_csv_image(csv_file, output_directory, crop_size):
    with open(csv_file, 'r') as file:
        reader = csv.reader(file)
        next(reader)

        for row in reader:
            image_filename = row[0]  # Assuming image filename is in the first column
            image_path = os.path.join(os.path.dirname(csv_file), image_filename)
            annotations = row[1:]  # Assuming annotations start from the second column

            # Load image
            image = Image.open(image_path)
            image_width, image_height = image.size

            # Calculate number of crops
            num_cols = image_width // crop_size
            num_rows = image_height // crop_size

            crop_annotations = {}

            # Iterate over crops
            for col in range(num_cols):
                for row_num in range(num_rows):
                    left = col * crop_size
                    top = row_num * crop_size
                    right = left + crop_size
                    bottom = top + crop_size

                    crop = image.crop((left, top, right, bottom))
                    crop.save(os.path.join(output_directory, f"{image_filename}_{col}_{row_num}.jpg"))  # Save crop as a new image

                    crop_key = f"{col}_{row_num}"
                    crop_annotations[crop_key] = []

                    # Extract the original coordinates
                    thecoords = Annochange.extract_bounds_from_csv(csv_file)
                    for thecoord in thecoords:
                        x_min, y_min, x_max, y_max = thecoords

                        # Calculate the new coordinates relative to the crop
                        new_x_min = max(int(x_min) - left, 0)
                        new_y_min = max(int(y_min) - top, 0)
                        new_x_max = min(int(x_max) - left, crop_size)
                        new_y_max = min(int(y_max) - top, crop_size)

                        # Check if the annotation is still within the crop boundaries
                        if new_x_min < new_x_max and new_y_min < new_y_max:
                            # Construct the updated annotation string
                            updated_annotation = f"{new_x_min},{new_y_min},{new_x_max},{new_y_max}"
                            crop_annotations[crop_key].append(updated_annotation)

            # Save annotations to CSV files
            for crop_key, annotations in crop_annotations.items():
                crop_csv_filename = f"{image_filename}_{crop_key}.csv"
                crop_csv_path = os.path.join(output_directory, crop_csv_filename)
                with open(crop_csv_path, 'w', newline='') as crop_csv_file:
                    writer = csv.writer(crop_csv_file)
                    for annotation in annotations:
                        writer.writerow(annotation.split(','))  # Write each annotation as a separate row






csvfile = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2box.csv")
image_path = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2.JPG")
overlap = 0.10  # No overlap between tiles
dir = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv")


split_csv_image(csvfile,dir,400)
