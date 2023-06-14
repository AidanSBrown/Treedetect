from deepforest.utilities import shapefile_to_annotations
import shapely
import geopandas
import pandas as pd

shapely.speedups.disable()



df = shapefile_to_annotations(
    shapefile=("/Users/aidanbrown/Desktop/newshp"), 
    rgb="/Users/aidanbrown/Desktop/Annotation.JPG", 
    convert_to_boxes=True,  
    )
# df = df.astype(pd.Int64Dtype())

print(df)
