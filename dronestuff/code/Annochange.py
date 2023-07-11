from deepforest import utilities, preprocess
import pandas as pd
import cv2



# # print(df)
# # num_annotations = len(df)
# # print("Number of annotations:", num_annotations)
# # # # Calculate the window ymin value
# # # window_ymin = 0  # Replace with your actual window ymin value


# anno = "/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno1boxes.csv"

# # df = pd.read_csv(anno)

# image_path = "/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno2large.png"
# #

# df = shapefile_to_annotations(
#     shapefile="/Users/aidanbrown/Desktop/Annolog/QGIS/denseboxestry4.shp", 
#     rgb="/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno2large.png", convert_to_boxes=False, 
#     savedir=".",
# )

# # df.to_csv('/Users/aidanbrown/Desktop/Annolog/imgandcsv/aaa.csv', index=False)

# df.to_csv("dense2test.csv",index=False)
# annotations = preprocess.split_raster(
#     path_to_raster=image_path,
#     annotations_file="dense2test.csv",
#     patch_size=1000,
#     patch_overlap=0,
#     base_dir=".",
#     allow_empty=False
# )





# df.to_csv(image_path,index=False)
annotations = preprocess.split_raster(
    path_to_raster=image_path,
    annotations_file="/Users/aidanbrown/Desktop/Annolog/imgandcsv/denseanno1boxes.csv",
    patch_size=1000,
    patch_overlap=0,
    base_dir=".",
    allow_empty=False
)



csv = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2box.csv")
image_path = ("/Users/aidanbrown/Desktop/Annolog/imgandcsv/negativesample2.JPG")
overlap = 0.10  # No overlap between tiles


preprocess.split_raster(
    path_to_raster=image_path,
    annotations_file=csv,
    patch_size=400,
    patch_overlap=0.10,
    base_dir=".",
    allow_empty=True
)




# preprocess.split_raster(csv,image,patch_size=400,
#                  patch_overlap=0.05,allow_empty=True)