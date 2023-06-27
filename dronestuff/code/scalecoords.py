import pyproj
import csv

#still need way to extract the geobounds from the 

def convert_pixel_to_geographic(pixel_coords, bounds, image_size, source_crs, target_crs):
    """
    Convert pixel coordinates to geographic coordinates within the given bounds.

    Args:
        pixel_coords (list of tuples): List of (x, y) pixel coordinates.
        bounds (tuple): Geographic bounds in the form (easting_min, northing_min, easting_max, northing_max).
        image_size (tuple): Image dimensions in the form (image_width, image_height).
        source_crs (str or pyproj.CRS): Source coordinate reference system.
        target_crs (str or pyproj.CRS): Target coordinate reference system.

    Returns:
        list of tuples: List of (longitude, latitude) geographic coordinates.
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
    geographic_coords = []
    for pixel_coord in pixel_coords:
        x, y = pixel_coords
        easting = easting_min + (x * x_scale)
        northing = northing_min + (y * y_scale)
        longitude, latitude = transformer.transform(easting, northing)
        coord = (latitude, longitude)

        if coord not in geographic_coords:
            geographic_coords.append(coord)

    return geographic_coords



pixel_coords = (500,1000)
bounds = (426241.07394, 4146563.16877, 426337.96704, 4146860.77327)
image_size = (1624, 5000)
source_crs = "EPSG:32618"
target_crs = "EPSG:4326"

coords = convert_pixel_to_geographic(pixel_coords, bounds, image_size, source_crs, target_crs)

#print (coords)

##need way to extract bounds from image info
#expand even more

pixel_coords_list = [(100, 200), (300, 400), (500, 600)]

# Call the function for each pixel coordinate
#geographic_coords_list = []
#for pixel_coords in pixel_coords_list:
   # geographic_coords = convert_pixel_to_geographic(pixel_coords, bounds, image_size, source_crs, target_crs)
   # geographic_coords_list.append(geographic_coords)

# Print the resulting geographic coordinates
#for i, geographic_coords in enumerate(geographic_coords_list):
  #  print(f"Pixel coordinates: {pixel_coords_list[i]}")
   # print(f"Geographic coordinates: {geographic_coords}")
   # print()



def coords_list(pixel_coords_list, csv_path, return_path = True):
     """
        Convert pixel coordinates to geographic coordinates within the given bounds and add the coordinates to the CSV file.

     Args:
        pixel_coords_list: list of pixel coordinate points in x,y order (ex. [(100, 200), (300, 400), (500, 600)])
        csv_path: path to CSV file to write coordinates to, if none the coordinates are not written
        return_path: If true, will return  coordinates as list in terminal, else will annotate at bottom of the csv file
        

     Returns:
        Every point given in both pixel coordiantes and ESPG 4326 lat and long coords 
        """

     # Call the function for each pixel coordinate
     geographic_coords_list = []
     for pixel_coords in pixel_coords_list:
        geographic_coords = convert_pixel_to_geographic(pixel_coords, bounds, image_size, source_crs, target_crs)
        geographic_coords_list.extend(geographic_coords)
   
     
     if csv_path:
        # Open the CSV file in write mode and add the geographic coordinates
        with open(csv_file, 'a', newline='') as file:
            writer = csv.writer(file)
            for pixel_coords, geographic_coords in zip(pixel_coords_list, geographic_coords_list):
                writer.writerow(list(pixel_coords) + list(geographic_coords))
     else:
         print("no csv file given")
   
     if return_path:
     # Print the resulting geographic coordinates
       for i, geographic_coords in enumerate(geographic_coords_list):
         print(f"Pixel coordinates: {pixel_coords_list[i]}")
         print(f"Geographic coordinates: {geographic_coords}")
         print()




#coords_list(pixel_coords_list, )
#print (coords_list)

csv_file = ('geo.csv')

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
        next(reader)
        for row in reader:
            x = float((float(row[3])+float(row[1]))/2)  # Extract average x coordinate from fourth and second colums
            y = float((float(row[4])+float(row[2]))/2)  # Extract average y coordinate fifth and third colums
            coordinates.append((x, y))
    return (coordinates)

coordinates = extract_coordinates_from_csv(csv_file)
#print(coordinates)



list = coords_list(coordinates, csv_file, return_path=False)
#print(list)



##NOTE: While the appending to the csv file works, it does not add to the rows, rather adds
#a **** ton of rows at the bottom, will sort out tomorrow 