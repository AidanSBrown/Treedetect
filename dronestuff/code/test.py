import csv
from PIL import Image
import os
import Annochange
import pandas as pd
import numpy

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

                crop = image.crop((left, top, right, bottom))

                crop_filename = f"{os.path.basename(image_filename)}_{col}_{row_num}.jpg"
                crop_path = os.path.join(output_directory, crop_filename)
                crop.save(crop_path)
        
        return left,top,right,bottom
        # things.append(left, top, right, bottom)



                
                

# def try_new_method (csv_file, output_directory, crop_size):
#     """
#     Crop image and csv file, splitting them for training data
#     """
#     reader = csv.reader(csv_file)
#     df = pd.read_csv(csv_file)
#     # reader = csv.reader(csv_file)
#     # next(reader)
#     # .iterrows, _, 
#     for row in reader: 
#         for _, row in df.iterrows():
#             image_filename = row['image_path']
#             image_class = row['label']
#             image_path = os.path.join(os.path.dirname(csv_file), image_filename)
#             x_min = row['xmin']
#             y_min = row['ymin']
#             x_max = row['xmax']
#             y_max = row['ymax']

#             image = Image.open(image_path)
#             image_width, image_height = image.size

#             num_cols = image_width // crop_size
#             num_rows = image_height // crop_size


#             for col in range(num_cols):
#                 for row_num in range(num_rows):
#                     left = col * crop_size
#                     top = row_num * crop_size
#                     right = left + crop_size
#                     bottom = top + crop_size

#                     crop = image.crop((left, top, right, bottom))

#                     crop_filename = f"{os.path.basename(image_filename)}_{col}_{row_num}.jpg"
#                     crop_path = os.path.join(output_directory, crop_filename)
#                     crop.save(crop_path)

#                     return left, top, right, bottom
                    
#             # crop_annotations = {(file_name): (bounds)}

#             if x_min >= left and y_min >= top and x_max <= right and y_max <= bottom:
            
#                 new_x_min = max(x_min - left, 0)
#                 new_y_min = max(y_min - top, 0)
#                 new_x_max = min(x_max - left, crop_size)
#                 new_y_max = min(y_max - top, crop_size)

#                 updated_annotation = f"{crop_filename},{new_x_min},{new_y_min},{new_x_max},{new_y_max},{image_class}"
#                 # crop_annotations.append(updated_annotation)


#             header = ("image_path", "xmin", "ymin", "xmax", "ymax", "label")

#             crop_csv_filename = f"{os.path.basename(image_filename)}_{col}_{row_num}.csv"
#             crop_csv_path = os.path.join(output_directory, crop_csv_filename)
#             with open(crop_csv_path, 'w', newline='') as crop_csv_file:
#                 writer = csv.writer(crop_csv_file)
#                 writer.writerow(header)
#                 writer.writerows([annotation.split(',') for annotation in crop_annotations])


        # for _, row in df.iterrows:
        # return left, top, right, bottom
    

# for row in reader:
#     image_filename = header[0]
#     image_path = os.path.join(os.path.dirname(csv_file), image_filename)


# def try_package(csv_file):
  
#     df = pd.read_csv(csv_file)
#     c = csv.reader(csv_file)
#     for row in c:
#         image_name = row['image_path']
    

#     height = numpy_image.shape[0]
#     width = numpy_image.shape[1]
#     if any(np.array([height, width]) < patch_size):
#         raise ValueError("Patch size of {} is larger than the image dimensions {}".format(
#             patch_size, [height, width]))


# {}_{}  {}{}   {}{}
#        ----   ____

csvfile = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/waytoomanypix/mixsample2box.csv")
image_path = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/waytoomanypix/midanno2.JPG")
overlap = 0.10  # No overlap between tiles
dir = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv")


# split_csv_image(csvfile,dir,800)


