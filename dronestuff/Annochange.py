from deepforest.utilities import shapefile_to_annotations
import shapely

shapely.speedups.disable()
#/Users/aidanbrown/Desktop/newshp/Fixforreal
#/Users/aidanbrown/Desktop/newshp/Fixforreal/FixFix.shp

##need to find a way to make the program ignore and then just simply not worry
#  about the non-geometry points, which in theory should let it just plot the rest 
#of the points and leave out a few weird trees

cc = shapefile_to_annotations(
    shapefile="/Users/aidanbrown/Desktop/newshp/smol", 
    rgb="/Users/aidanbrown/Desktop/DroneIMG/Small1.png", 
    convert_to_boxes=True,  
    )

# df = df.astype(pd.Int64Dtype())

print(cc)
