from deepforest import main, utilities, get_data
import rasterio
import geopandas as gpd
from PIL import Image


m = main.deepforest()
m.use_release(check_release=False)


#img = "dronestuff/Data/georeftest/Geotest2.tif"
#root_dir = '/Users/aidanbrown/Documents/dev/TreeDetect/dronestuff/Data/georeftest'


img = "dronestuff/Data/georeftest/Geotest2.tif"
root_dir = '/Users/aidanbrown/Documents/dev/TreeDetect/dronestuff/Data/georeftest'
r = rasterio.open(img)
#crs = 32618
transform = r.transform 


df = m.predict_image(path=img)
gdf = utilities.boxes_to_shapefile(df, root_dir, projected=True, flip_y_axis=False)

print (gdf.total_bounds)
print (gdf.crs)


def convert_geotiff_to_jpeg(input_file, output_file):
    # Open the GeoTIFF file
    geotiff_image = Image.open(input_file).convert("RGB")

    # Convert to JPEG
    geotiff_image.convert("RGB").save(output_file, "JPEG")


input_file = "dronestuff/Data/georeftest/Geotest2.tif"
output_file = "output.jpg"
convert_geotiff_to_jpeg(input_file, output_file)


##need to make the image into a readable format for the predict_tile 
#png = Image.open(img).convert('RGBA')
#background = Image.new('RGBA', png.size, (255,255,255))

#alpha_composite = Image.alpha_composite(background, png)
#alpha_composite.save('newgeotest.jpg', 'JPEG', quality=80)

Bdf = m.predict_tile(output_file, return_plot=True, 
                                      patch_size = 600, patch_overlap = 0.25, 
                                      color = (255, 100, 50), thickness = int(3)
                                     )
Bgdf = utilities.boxes_to_shapefile(Bdf, root_dir, projected=True, flip_y_axis=False)

##have gotten both the geolocate and the image now, but they are seperate, need to combine them
#also fails at line 53