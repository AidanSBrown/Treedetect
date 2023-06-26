import pyproj

utm_zone = 18
utm_band = 'N'
x = 653.0
y = 1235.0

#utm_proj = pyproj.Proj(proj='utm', zone=utm_zone, ellps='WGS84', north=(utm_band=='N'))
#lon, lat = utm_proj(x, y, inverse=True)

#print("Latitude:", lat)
#print("Longitude:", lon)

#tif one total coords
#EPSG:32618
easting_min = 426241.07394 
northing_min = 4146563.16877 
easting_max = 426337.96704 
northing_max = 4146860.77327

image_width =1624
image_height = 5000


x_scale = (426337.96704 - 426241.07394) / 1624
y_scale = (4146860.77327 - 4146563.16877) / 5000

x_scale = (easting_max - easting_min) / image_width
y_scale = (northing_max - northing_min) / image_height


image_x_min = (easting_min - easting_min) / x_scale
image_y_min = (northing_min - northing_min) / y_scale
image_x_max = (easting_max - easting_min) / x_scale
image_y_max = (northing_max - northing_min) / y_scale

easting = easting_min + (x * x_scale)
northing = northing_min + (y * y_scale)


utm_proj = pyproj.Proj(proj='utm', zone=utm_zone, ellps='WGS84', north=(utm_band=='N'))
lon, lat = utm_proj(easting, northing, inverse=True)

print (lat)
print (lon)
