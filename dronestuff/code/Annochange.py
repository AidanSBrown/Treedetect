from deepforest.utilities import shapefile_to_annotations



df = shapefile_to_annotations(
    shapefile="/Users/aidanbrown/Desktop/Annolog/QGIS/mid3dead.shp", 
    rgb="/Users/aidanbrown/Desktop/Annolog/img/mid3.png", convert_to_boxes=False, 
    savedir=".",
)

print(df)
num_annotations = len(df)
print("Number of annotations:", num_annotations)
# # Calculate the window ymin value
# window_ymin = 0  # Replace with your actual window ymin value

df.to_csv('/Users/aidanbrown/Desktop/Annolog/imgandcsv/aaa.csv', index=False)


