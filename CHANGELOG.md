# Changelog

## 1.0.1 (2026-12-14)

- **Python 3.14 support.** `requires-python` is now `>=3.12` (tested on 3.12, 3.13 and 3.14).
- **No more `rasterstats` (and so no `fiona`/GDAL build).** `height_from_chm` and `marsh_distance` read the pixel
  under each crown centre with `rasterio`, as `getelevation` already did. Values are unchanged (checked on 30
  real flights); `fiona` had no Python 3.14 package, so installing on 3.14 tried to build it from source.

## 1.0.0 (2026-12-13)

First public release, the version behind the 2026 analysis in which every flight was re-detected with the 2026
models.

- **Detection:** two DeepForest detectors (live crowns, standing-dead snags) on 50 m patches sized from the
  raster's ground sampling distance; a crop classifier settles live/dead overlaps (`resolve_overlaps`).
  `MortalityPrediction()` loads the published weights (Hugging Face `aidansbrown/coastaltreemodels`,
  DOI 10.57967/hf/12385) when no paths are given; `treedetect train` works with or without a validation CSV.
- **Georeferencing and attributes:** `treedetect georef` / `georeference_site_year` turn pixel boxes into boxes in
  the orthomosaic's projected CRS and add elevation, canopy height, shrub/tree class, the tidal index Z* and
  distance to marsh; rasters and layers may be in other CRSs.
- **Filters:** ordered per-detection rules (whole-box marsh on polygon or raster layers, girdled or experimental
  plots from a year, drawn areas, boxes removed in a manual review and their earlier detections).
- **Tracking and analysis inputs:** a vectorised IoU/IoMin tracker with running-mean anchors, wide-to-long
  conversion, the combined transitions table and the survival panel (mortality, the replacement-evidence fall
  rule, first-death censoring).
- **Markov model:** `community_table` (composition and raw mortality and fall rates per Z* band),
  `transition_matrix` (annual Canopy/Shrub/Snag/Fallen probabilities) and optional
  `canopy_opening_recruitment`.
- Python 3.12 and 3.13, numpy 1.26 or 2; a pytest suite for every stage; example data in `examples/`.
