import csv
import pyproj

pixel_coords = (500,1000)
bounds = (426241.07394, 4146563.16877, 426337.96704, 4146860.77327)
image_size = (1624, 5000)
source_crs = "EPSG:32618"
target_crs = "EPSG:4326"
csv_file = ('geo.csv')


import pyproj
import csv

def convert_pixel_to_geographic(pixel_coords, bounds, image_size, source_crs, target_crs):
    """
    Convert pixel coordinates of an image to geographic latitude and longitude in decimal degrees

    Args:
        pixel_coords (tuple): Pixel coordinates (x, y).
        bounds (tuple): Geographic bounds in the form (easting_min, northing_min, easting_max, northing_max).
        image_size (tuple): Image dimensions in the form (image_width, image_height).
        source_crs (str or pyproj.CRS): Source coordinate reference system.
        target_crs (str or pyproj.CRS): Target coordinate reference system.

    Returns:
        tuple: (longitude, latitude) geographic coordinates.
    """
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
    coord = (longitude, latitude)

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


def geo_convert(csv_file, bounds, image_size, source_crs, target_crs):
    """
    Function that combines the functions of two others to streamline taking pixel coordinates from a csv file, converting them to geographic latitude and longitude, and reannotating the csv file with the data

    Args:
        csv_file: A csv file from which to take pixel coordinates and to reannotate to (Note: Must be in label, x_min, y_min, x_max, y_max order)
        bounds: The geographic bounds of the image that the csv file is taken from (Noteforself: Way to streamline this part?)
        image_size: Image size in pixels, x,y order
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
        coord = convert_pixel_to_geographic(pixel_coord, bounds, image_size, source_crs, target_crs)
        geographic_coords.append(coord)

        # Annotate geographic coordinates to the CSV file
        with open(csv_file, 'r') as file:
            rows = list(csv.reader(file))
            rows[i+1] += coord  # Append the geographic coordinates to the corresponding row

        with open(csv_file, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(rows)

    return geographic_coords


geographic_coords = geo_convert(csv_file, bounds, image_size, source_crs, target_crs)

