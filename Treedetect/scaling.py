import newcoord
import csv
import pyproj

coords = (100,100)
image = ('/Users/aidanbrown/Desktop/phillips_june18_2019 reanalyze_transparent_mosaic_group1_1_1 (1).tif')
source_crs = "EPSG:32618"
target_crs = "EPSG:4326"

# d = newcoord.get_bounds(image)
# f = newcoord.get_size(image)
# print(d)
# print(f)
# coord = newcoord.convert_pixel_to_geographic(coords, image, source_crs, target_crs)

# print (coord)



def pix_density(image, returns=False):
    """
    Get pixel density of an image

    Args:
        Image: Path to image for extracting size and bounds 
        Returns: If true, returns pixel density is .... else just returns number for further use

    Returns:
       pixel density
    """
    # Get the info of the image
    bounds = newcoord.get_bounds(image)
    image_size = newcoord.get_size(image)

    source_crs = "EPSG:32618"
    target_crs = "EPSG:4326"
    # Create the coordinate transformation
    transformer = pyproj.Transformer.from_crs(source_crs, target_crs, always_xy=True)

    # Extract the bounds and image size
    easting_min, northing_min, easting_max, northing_max = bounds
    image_width, image_height = image_size

    # Calculate the scaling factors
    x_scale = (easting_max - easting_min) / image_width
    y_scale = (northing_max - northing_min) / image_height

   # Calculate pixel density
    pixel_density = (x_scale + y_scale) / 2

    if returns:
        return (f"pixel density is {pixel_density} meters per pixel")
    else:
        return (pixel_density)


image = ("/Users/aidanbrown/Desktop/2019_YELL_2_528000_4978000_image_crop2.png")
d = pix_density(image, returns=True)

print(d)

