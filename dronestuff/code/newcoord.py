import csv
import pyproj
from PIL import Image
import pandas as pd
import geopandas as gpd
import rasterio

pixel_coords = (500,1000)
#bounds = (426241.07394, 4146563.16877, 426337.96704, 4146860.77327)
#image_size = (1624, 5000)
source_crs = "EPSG:32618"
target_crs = "EPSG:4326"
csv_file = ('fullanno1.csv')
image = 'dronestuff/Data/georeftest/Geotest2.tif'

#import pyproj
#import csv

def get_bounds(image):
    """
    Extracts the total bounds from an image for use in other functions

    Args:
        Image(Str): path to geotif image
    
    Returns:
        Tuple: geographic bounds, relative to crs (xmin, ymin, xmax, ymax)
    """
    with rasterio.open(image) as df:
        geobounds = df.bounds

    return tuple(geobounds)


def get_size(image):
    """
    Extracts the pixel size of an image for use in other functions

    Args:
        Image(Str): path to geotif image
    
    Returns:
        Tuple: image size in x,y format
    """
    imagenew = Image.open(image)
    size = imagenew.size
    return size

bounds = get_bounds(image)
size = get_size(image)

##this is an ok way of extracting bounds from an image, but requires a little manual
#copying, to get it to be more streamlines, image would need to be added to two functions


def convert_pixel_to_geographic(pixel_coords, image, source_crs, target_crs):
    """
    Convert pixel coordinates of an image to geographic latitude and longitude in decimal degrees

    Args:
        pixel_coords (tuple): Pixel coordinates (x, y).
        Image: Path to image for extracting size and bounds 
        source_crs (str or pyproj.CRS): Source coordinate reference system.
        target_crs (str or pyproj.CRS): Target coordinate reference system.

    Returns:
        tuple: (longitude, latitude) geographic coordinates.
    """
    # Get the info of the image
    bounds = get_bounds(image)
    image_size = get_size(image)


    # Create the coordinate transformation
    transformer = pyproj.Transformer.from_crs(source_crs, target_crs, always_xy=True)

    # Extract the bounds and image size
    easting_min, northing_min, easting_max, northing_max = bounds
    image_width, image_height = image_size

    # Calculate the scaling factors
    x_scale = (easting_max - easting_min) / image_width
    y_scale = (northing_max - northing_min) / image_height

    # Convert pixel coordinates to geographic coordinates
    x, y = pixel_coords
    easting = easting_min + (x * x_scale)
    northing = northing_min + (y * y_scale)
    longitude, latitude = transformer.transform(easting, northing)
    coord = (latitude, longitude)

    return coord


def extract_coordinates_from_csv(csv_file):
    """
    Extract x and y coordinates from a CSV file.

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
            x = float((float(row[3])+float(row[1]))/2)  # Extract average x coordinate from fourth and second colums
            y = float((float(row[4])+float(row[2]))/2)  # Extract average y coordinate fifth and third colums
            coordinates.append((x, y))
    return coordinates


def geo_convert(csv_file, image, source_crs, target_crs):
    """
    Function that combines the functions of two others to streamline taking pixel coordinates from a csv file, converting them to geographic latitude and longitude, and reannotating the csv file with the data

    Args:
        csv_file: A csv file from which to take pixel coordinates and to reannotate to (Note: Must be in label, x_min, y_min, x_max, y_max order)
        Image: Path to image for extracting size and bounds 
        source_crs: Crs for the image (ex "EPSG:32618")
        tagret crs: Expected CRS output, note "EPSG:4326" is standard lat/long

    Returns: 
        Annotates the target crs (lat/long) to the given csv file
    """
    # Extract pixel coordinates from CSV file
    pixel_coords = extract_coordinates_from_csv(csv_file)

    # Convert pixel coordinates to geographic coordinates
    geographic_coords = []
    for i, pixel_coord in enumerate(pixel_coords):
        coord = convert_pixel_to_geographic(pixel_coord, image, source_crs, target_crs)
        geographic_coords.append(coord)

        # Annotate geographic coordinates to the CSV file
        with open(csv_file, 'r') as file:
            rows = list(csv.reader(file))
            rows[i+1] += coord  # Append the geographic coordinates to the corresponding row

        with open(csv_file, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(rows)

    return geographic_coords


geographic_coords = geo_convert(csv_file, image, source_crs, target_crs)

##is target crs unnecessary and I just want to convert to standard ESPG:4326??










# ##single coord prediction
# import pyproj

# utm_zone = 18
# utm_band = 'N'
# x = 653.0
# y = 1235.0

# #utm_proj = pyproj.Proj(proj='utm', zone=utm_zone, ellps='WGS84', north=(utm_band=='N'))
# #lon, lat = utm_proj(x, y, inverse=True)

# #print("Latitude:", lat)
# #print("Longitude:", lon)

# #tif one total coords
# #EPSG:32618
# easting_min = 426241.07394 
# northing_min = 4146563.16877 
# easting_max = 426337.96704 
# northing_max = 4146860.77327

# image_width =1624
# image_height = 5000


# x_scale = (426337.96704 - 426241.07394) / 1624
# y_scale = (4146860.77327 - 4146563.16877) / 5000

# x_scale = (easting_max - easting_min) / image_width
# y_scale = (northing_max - northing_min) / image_height


# image_x_min = (easting_min - easting_min) / x_scale
# image_y_min = (northing_min - northing_min) / y_scale
# image_x_max = (easting_max - easting_min) / x_scale
# image_y_max = (northing_max - northing_min) / y_scale

# easting = easting_min + (x * x_scale)
# northing = northing_min + (y * y_scale)


# utm_proj = pyproj.Proj(proj='utm', zone=utm_zone, ellps='WGS84', north=(utm_band=='N'))
# lon, lat = utm_proj(easting, northing, inverse=True)

# print (lat)
# print (lon)
