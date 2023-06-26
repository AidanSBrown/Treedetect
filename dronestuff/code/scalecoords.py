import pyproj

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

print (coords)

##need way to extract bounds from image info
#expand even more