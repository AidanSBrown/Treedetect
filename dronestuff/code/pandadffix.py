import fiona

shp_file = '/Users/aidanbrown/Desktop/Annolog/Batch2QGIS/batch_2_6 copy.shp'
c = fiona.open(shp_file)
one = c.bounds # Returns (minx, miny, maxx, maxy)
# (-8.621389, 49.911659, 1.749444, 60.844444)


other = '/Users/aidanbrown/Desktop/Annolog/Batch2QGIS/testingweird.shp'
c = fiona.open(other)
two = c.bounds

print(one)
print(two)


qwe = "/Users/aidanbrown/Desktop/Annolog/Batch2QGIS/batch_2_6_dead.shp"

c = fiona.open(qwe)
three = c.bounds
print(three)


rty = "/Users/aidanbrown/Desktop/Annolog/Batch2QGIS/batch_2_6_dead2.shp"
four= c.bounds
print(four)