import rasterio

tiff_file = "/Users/aidanbrown/Desktop/Geotest2.tif"
dataset = rasterio.open(tiff_file)

bounds = dataset.bounds
xmin = bounds.left
ymin = bounds.bottom
xmax = bounds.right
ymax = bounds.top




tfw_file = "/Users/aidanbrown/Desktop/phillips_sept_2_2020_reanalyze_transparent_mosaic_group1_2_1.tfw"
with open(tfw_file) as f:
    lines = f.readlines()
    tfw_params = [float(line) for line in lines]

print(tfw_params)



tfw_xmin = tfw_params[4]
tfw_ymin = tfw_params[5]
tfw_xmax = tfw_xmin + tfw_params[0] * dataset.width
tfw_ymax = tfw_ymin + tfw_params[3] * dataset.height

bounds_match = (xmin == tfw_xmin and xmax == tfw_xmax and ymin == tfw_ymin and ymax == tfw_ymax)

prj_file = "/Users/aidanbrown/Desktop/phillips_sept_2_2020_reanalyze_transparent_mosaic_group1_2_1.prj"
with open(prj_file) as f:
    prj_content = f.read()

print (prj_content)

print (bounds_match)