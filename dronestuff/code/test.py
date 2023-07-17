import csv
from PIL import Image
import os
import Annochange



def split_csv_images(csv_file, output_directory, crop_size):
    with open(csv_file, 'r') as file:
        reader = csv.reader(file)
        next(reader)

        for row in reader:
            image_filename = row[0]  # Assuming image filename is in the first column
            image_class = row[5]
            image_path = os.path.join(os.path.dirname(csv_file), image_filename)
            annotations = row[1:]  # Assuming annotations start from the second column

            # Load image
            image = Image.open(image_path)
            image_width, image_height = image.size

            # Calculate number of crops
            num_cols = image_width // crop_size
            num_rows = image_height // crop_size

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
            crop_annotations = []
           

            x_min = int(annotations[0]) 
            y_min = int(annotations[1])
            x_max = int(annotations[2])
            y_max = int(annotations[3])
            label = str(annotations[4])

            if x_min >= left and y_min >= top and x_max <= right and y_max <= bottom in crop_key:
                new_x_min = max(x_min - left, 0)
                new_y_min = max(y_min - top, 0)
                new_x_max = min(x_max - left, crop_size)
                new_y_max = min(y_max - top, crop_size)

                updated_annotation = f"{image_filename},{new_x_min},{new_y_min},{new_x_max},{new_y_max},{label}"
                crop_annotations.append(updated_annotation)

                header = ("image_path", "xmin", "ymin", "xmax", "ymax", "label")

                crop_csv_filename = f"{image_filename}_{crop_key}.csv"
                crop_csv_path = os.path.join(output_directory, crop_csv_filename)
                with open(crop_csv_path, 'w', newline='') as crop_csv_file:
                    writer = csv.writer(crop_csv_file)
                    writer.writerow(header)

                    for annotation in crop_annotations:
                        writer.writerow(annotation.split(','))

                    if not crop_annotations:  # If no annotations for the crop, write a default entry
                        writer.writerow([image_filename, 0, 0, 0, 0, image_class])



import pandas as pd
import os
from PIL import Image

def split_csv_image(csv_file, output_directory, crop_size):
    # Read the CSV file into a pandas DataFrame
    df = pd.read_csv(csv_file)

    # Iterate over each row in the DataFrame
    for index, row in df.iterrows():
        image_filename = row['image_path']
        image_class = row['label']
        image_path = os.path.join(os.path.dirname(csv_file), image_filename)
        x_min = row['xmin']
        y_min = row['ymin']
        x_max = row['xmax']
        y_max = row['ymax']

        # Load image
        image = Image.open(image_path)
        image_width, image_height = image.size

        # Calculate number of crops
        num_cols = image_width // crop_size
        num_rows = image_height // crop_size

        # Iterate over crops
        for col in range(num_cols):
            for row_num in range(num_rows):
                left = col * crop_size
                top = row_num * crop_size
                right = left + crop_size
                bottom = top + crop_size

                # Check if the crop is within the image bounds
                if right <= image_width and bottom <= image_height:
                    # Crop the image
                    crop = image.crop((left, top, right, bottom))

                    # Save the crop as a new image
                    crop_filename = f"{os.path.basename(image_filename)}_{col}_{row_num}.jpg"
                    crop_path = os.path.join(output_directory, crop_filename)
                    crop.save(crop_path)

                    # Calculate the new coordinates relative to the crop
                    new_x_min = max(x_min - left, 0)
                    new_y_min = max(y_min - top, 0)
                    new_x_max = min(x_max - left, crop_size)
                    new_y_max = min(y_max - top, crop_size)

                    # Construct the updated annotation DataFrame
                    updated_annotation = pd.DataFrame([[crop_filename, new_x_min, new_y_min, new_x_max, new_y_max, image_class]],
                                                      columns=['image_path', 'xmin', 'ymin', 'xmax', 'ymax', 'label'])

                    # Save the annotation to the corresponding CSV file
                    crop_csv_filename = f"{os.path.basename(image_filename)}_{col}_{row_num}.csv"
                    crop_csv_path = os.path.join(output_directory, crop_csv_filename)
                    updated_annotation.to_csv(crop_csv_path, index=False)

# for row in reader:
#     image_filename = header[0]
#     image_path = os.path.join(os.path.dirname(csv_file), image_filename)



# def split_image_and_annotations(csv_file, output_directory, crop_size):
#     with open(csv_file, 'r') as file:
#         reader = csv.reader(file)
#         header = next(reader)

#         for row in reader:
#          image_filename = header[0]
#          image_path = os.path.join(os.path.dirname(csv_file), image_filename)


#         # Find the column indices for required fields
#         image_path_index = header.index('image_path')
#         x_min_index = header.index('xmin')
#         y_min_index = header.index('ymin')
#         x_max_index = header.index('xmax')
#         y_max_index = header.index('ymax')

#         # Iterate over each row in the CSV file
#         for row in reader:
#             image_path = row[image_path_index]
#             x_min = int(row[x_min_index])
#             y_min = int(row[y_min_index])
#             x_max = int(row[x_max_index])
#             y_max = int(row[y_max_index])

#             # Load image
#             image = Image.open(image_path)
#             image_width, image_height = image.size

#             # Calculate number of crops
#             num_cols = image_width // crop_size
#             num_rows = image_height // crop_size

#             # Iterate over crops
#             for col in range(num_cols):
#                 for row_num in range(num_rows):
#                     left = col * crop_size
#                     top = row_num * crop_size
#                     right = left + crop_size
#                     bottom = top + crop_size

#                     # Check if the crop is within the image bounds
#                     if right <= image_width and bottom <= image_height:
#                         # Crop the image
#                         crop = image.crop((left, top, right, bottom))

#                         # Save the crop as a new image
#                         crop_filename = f"{os.path.basename(image_path)}_{col}_{row_num}.jpg"
#                         crop_path = os.path.join(output_directory, crop_filename)
#                         crop.save(crop_path)

#                         # Calculate the new coordinates relative to the crop
#                         new_x_min = max(x_min - left, 0)
#                         new_y_min = max(y_min - top, 0)
#                         new_x_max = min(x_max - left, crop_size)
#                         new_y_max = min(y_max - top, crop_size)

#                         # Construct the updated annotation string
#                         updated_annotation = [crop_filename, new_x_min, new_y_min, new_x_max, new_y_max]

#                         # Save the annotation to the corresponding CSV file
#                         crop_csv_filename = f"{os.path.basename(image_path)}_{col}_{row_num}.csv"
#                         crop_csv_path = os.path.join(output_directory, crop_csv_filename)
#                         with open(crop_csv_path, 'w', newline='') as crop_csv_file:
#                             writer = csv.writer(crop_csv_file)
#                             writer.writerow(header)
#                             writer.writerow(updated_annotation)



# {}_{}  {}{}   {}{}
#        ----   ____

csvfile = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2box.csv")
image_path = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2.JPG")
overlap = 0.10  # No overlap between tiles
dir = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv")


split_csv_image(csvfile,dir,400)
