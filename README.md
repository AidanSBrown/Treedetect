# Treedetect

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25176795.svg)](https://doi.org/10.5281/zenodo.25176795)
[![PyPI](https://img.shields.io/pypi/v/treedetect)](https://pypi.org/project/treedetect/)
[![Model DOI](https://img.shields.io/badge/model%20DOI-10.57967%2Fhf%2F12385-blue)](https://doi.org/10.57967/hf/12385)

**Treedetect** turns drone orthomosaics of a forest into individual, georeferenced trees, each labelled
**alive** or **dead**, and follows the same trees across yearly flights. It was built for the
[Gedan Lab](https://gedanlab.com/)'s work on coastal tree mortality and the forest-to-marsh transition along the
Mid-Atlantic coast, and the pipeline applies to other forests and mortality events such as fire or drought.

Two [DeepForest](https://github.com/weecology/deepforest) detectors, one trained on living crowns and one on
standing-dead snags, run over each tile. Where they disagree, a crop classifier decides alive or dead. The package
then georeferences each crown, attaches elevation, canopy height, a tidal elevation index and distance to marsh,
removes detections in mapped marsh, and links crowns across years into per-tree life histories.

![Live (green) and standing-dead (red) crown detections on a drone tile at Monie Bay, MD (2025)](https://raw.githubusercontent.com/aidansbrown/Treedetect/v1.0.0/docs/Mb_predictions.jpg)

*Live crowns (green) and standing-dead snags (red) at Monie Bay, Maryland (2025).*

![Live (green) and standing-dead (red) crown detections on a drone tile at Milford Neck, DE (2026)](https://raw.githubusercontent.com/aidansbrown/Treedetect/v1.0.0/docs/milford_neck_predictions.jpg)

*Milford Neck, Delaware (2026).*

![Detections with crown-segmentation masks at Phillips Creek, VA (2019)](https://raw.githubusercontent.com/aidansbrown/Treedetect/v1.0.0/docs/segmentexample.jpg)

*Crown outlines from [Segment Anything](https://github.com/facebookresearch/segment-anything), Phillips Creek, Virginia (2019).*

## How it works

1. **Preprocessing.** [`utils.py`](https://github.com/aidansbrown/Treedetect/blob/v1.0.0/src/Treedetect/utils.py)'s `patch_size_from_raster` / `split_raster_into_patches` read
   each raster's ground sampling distance (GSD) and cut patches at a fixed **50 m real-world extent**
   (`ceil(50 / gsd)` px), so patches have the same real-world size in training, testing and detection.
2. **Two models.** [`liveanddeadmodels.py`](https://github.com/aidansbrown/Treedetect/blob/v1.0.0/src/Treedetect/liveanddeadmodels.py) runs a **LiveModel** and a **DeadModel** (two
   single-class DeepForest detectors) over the tile and merges their predictions. The live/dead split was needed
   because class imbalance limited recall on dead trees in a combined model. Where a live and a dead prediction overlap, a **CropModel** classifier looks at the
   area covering both boxes and keeps the box of the class it chooses. This resolves much of the disagreement
   between the two detectors and assigns one label, dropping incorrectly overlapping predictions between the two models.
3. **Georeference and measure.** [`utils.py`](https://github.com/aidansbrown/Treedetect/blob/v1.0.0/src/Treedetect/utils.py) maps pixel boxes to real-world coordinates
   (`geo_convert`) and attaches canopy height, elevation, distance to marsh, the tidal index Z\*, salinity and
   crown greenness to each tree. `georeference_site_year` runs these steps for a whole flight and removes
   detections in mapped marsh ([`filters.py`](https://github.com/aidansbrown/Treedetect/blob/v1.0.0/src/Treedetect/filters.py)).
4. **Track through time.** [`treetrack.py`](https://github.com/aidansbrown/Treedetect/blob/v1.0.0/src/Treedetect/treetrack.py) matches the same individual across yearly surveys,
   giving per-tree life histories and the transition tables (`build_combined_transitions`,
   `build_survival_panel`).
5. **Markov model.** `community_table` gives, for each site and elevation (Z\*) band, the share of canopy trees,
   shrubs and snags and the raw annual mortality and fall rates; `transition_matrix` turns these into annual
   transition probabilities between Canopy, Shrub, Snag and Fallen. `canopy_opening_recruitment` optionally adds
   shrub recruitment.

## Install

```bash
pip install treedetect
```

Python 3.12 or 3.13. The distribution is `treedetect`; the import name is `Treedetect`.

**Inputs.** An RGB(A) GeoTIFF orthomosaic in a projected CRS in metres (for example the local UTM zone); crown
boxes take that CRS. Elevation, canopy-height and marsh layers can be in any CRS and are reprojected. Z\* needs the
site's mean sea level and mean high water in the DEM's vertical datum; built-in values cover the Gedan Lab sites.
The released weights were trained on Mid-Atlantic coastal forest; validate them, or retrain, before using them
elsewhere.

## Examples

### Model weights

The trained models live on Hugging Face at
[`aidansbrown/coastaltreemodels`](https://huggingface.co/aidansbrown/coastaltreemodels)
(DOI [10.57967/hf/12385](https://doi.org/10.57967/hf/12385), CC BY 4.0):

| file | model |
|---|---|
| `currentmodels/2026_livemodel.pth` | live-crown detector (2026), the default |
| `currentmodels/2026_deadmodel.pth` | standing-dead (snag) detector (2026), the default |
| `crop/cropmodel.ckpt` | alive/dead crop classifier that settles overlapping detections |
| `oldmodels/` | an earlier detector generation |

**Automatic.** `treedetect predict` and `MortalityPrediction()` download the three default files (~540 MB) the
first time they run and reuse them from the Hugging Face cache (`~/.cache/huggingface/hub`) afterwards. No account
or login is needed.

**Download once, use anywhere.** For a cluster or a machine without internet, fetch the files into a folder and
pass their paths:

```bash
hf download aidansbrown/coastaltreemodels currentmodels/2026_livemodel.pth currentmodels/2026_deadmodel.pth \
    crop/cropmodel.ckpt --local-dir models
treedetect predict --image_path tile.tif --livemodel models/currentmodels/2026_livemodel.pth \
    --deadmodel models/currentmodels/2026_deadmodel.pth --cropmodel models/crop/cropmodel.ckpt
```

The same paths go to `MortalityPrediction(livemodel=..., deadmodel=..., cropmodel=...)`. Please cite the weights
alongside the package when you publish results made with them. The optional Segment Anything checkpoint for
crown outlines (`treedetect sam`) comes from the [SAM repository](https://github.com/facebookresearch/segment-anything).

### Running the pipeline

**Detect trees on an orthomosaic.**

```bash
treedetect predict --image_path tile.tif            # -> tile_predictions.csv
treedetect predict --image_path tile.tif --plot     # also an annotated image
```

```python
from Treedetect.liveanddeadmodels import MortalityPrediction

predictor = MortalityPrediction()                   # the published 2026 weights; or pass livemodel=, deadmodel=, cropmodel=
crowns = predictor.predict(tile_path="tile.tif")    # one row per crown: pixel box, Alive/Dead, score
```

**Georeference and measure one flight**, then remove crowns inside mapped marsh:

```bash
treedetect georef --raw tile_predictions.csv --image_path tile.tif --site pc --year 2025 \
    --dem dem.tif --chm dsm_2025.tif --msl 0.077 --mhw 0.633 --marsh marsh.shp --output pc_2025_full.csv
```

**Track trees across years.** [`examples/track_milford_neck.py`](https://github.com/aidansbrown/Treedetect/blob/v1.0.0/examples/track_milford_neck.py) runs on the
three example flights in [`examples/data`](https://github.com/aidansbrown/Treedetect/tree/v1.0.0/examples/data) with no weights or rasters:

```python
from Treedetect.treetrack import track_trees, convert_wide_to_long

files = {2021: "examples/data/mn_2021_full.csv",
         2022: "examples/data/mn_2022_full.csv",
         2023: "examples/data/mn_2023_full.csv"}
trees = convert_wide_to_long(track_trees("mn", files))    # one row per tree per flight
```

`treedetect -h` lists every command, including `train`, `evaluate` and `sam`.

## Main functions

Each function lives in `Treedetect.<module>` (e.g. `from Treedetect.utils import georeference_site_year`).

**Detection** (`liveanddeadmodels`, `weights`)

| function | what it does | CLI |
|---|---|---|
| `MortalityPrediction().predict(tile_path)` | live and dead detectors on an orthomosaic, overlaps settled by the crop classifier; one row per crown (pixel box, Alive/Dead, score) | `predict` |
| `LiveModel(model).train(csv_annotations, validation_path)`, `DeadModel(...).train(...)` | fine-tune a detector on your own annotations | `train` |
| `LiveModel(model).evaluate(testfile_list)`, `DeadModel(...).evaluate(...)` | box recall and precision against test annotations | `evaluate` |
| `weights.download(kind)` | local path of a published weight file (`"live"`, `"dead"`, `"crop"`), downloaded once | |

**Training data** (`utils`, `cropmodel`)

| function | what it does | CLI |
|---|---|---|
| `split_raster_into_patches(raster, output_dir)` | cut an orthomosaic into 50 m image patches for annotation | |
| `ls_json_to_deepforest(json_path, output_csv_path)` | Label Studio export to a DeepForest training CSV | |
| `split_train_val(csv_in, val_frac)` | train/validation split by image | |
| `cropmodel.create_crop_dataset(...)`, `cropmodel.evaluate_on_test_set(...)` | crop images for the alive/dead classifier, and score a trained classifier | |

**Georeferencing and attributes** (`utils`)

| function | what it does | CLI |
|---|---|---|
| `georeference_site_year(raw, tile, site, year, dem=, chm=, dtm=, rules=)` | one flight end to end: georeference, attach attributes, apply filters | `georef` |
| `geo_convert(dataframe=, image_path=)` | pixel boxes to coordinates in the orthomosaic's CRS | |
| `getelevation(dem_path, df=)` | ground elevation at each crown's centre | |
| `height_from_chm(chm_path, df=)` | canopy height from a CHM or floor-to-zero DSM | |
| `classify_shrub(df=)` | shrub or tree by canopy height | |
| `z_elevation(site, df=)` | tidal elevation index Z\* = (elevation - MSL) / (MHW - MSL) | |
| `marsh_distance(path, df=)` | distance to marsh from a distance-to-marsh raster | |
| `get_salinity(path, df=)` | salinity from a salinity raster | |
| `csvannotoshp(df=, output_path=)` | crowns to a shapefile for QGIS | |

**Filtering** (`filters`)

| function | what it does | CLI |
|---|---|---|
| `filter_predictions(df, rules, year)` | apply ordered rules (mapped marsh, experimental plots, drawn areas, boxes removed in a manual review); adds `reason` and `kept` | `georef --marsh`, `--exclusions` |
| `marsh_flags(df, layer)` | whole box inside mapped marsh, from a polygon or raster layer | |

**Canopy traits** (`fcc`, `SAM`)

| function | what it does | CLI |
|---|---|---|
| `fcc.add_fcc_to_csv(rgb_path, df=)` | canopy greenness: share of green pixels in each crown, calibrated to the tile's live crowns | |
| `fcc.plot_tree_health_comparison(...)`, `fcc.visualize_synthetic_ndvi(...)` | visual checks of the greenness index | |
| `SAM.process_sam1_crowns_chipped(csv_path, image_path, shapefile_outpath)` | crown outlines and crown area with Segment Anything | `sam` |

**Tracking and the Markov model** (`treetrack`)

| function | what it does | CLI |
|---|---|---|
| `track_trees(site, {year: csv})` | link crowns across yearly flights into trees | `track` |
| `convert_wide_to_long(df)` | one row per tree per flight | `track` |
| `discover_site_files(base_dir)`, `process_site(site, files, output_dir)` | find per-year files by site; track and write one site | `track` |
| `build_combined_transitions(tracked_dir, datums, salmax)` | combine tracked sites; Z\*, exclusions, shrub/tree class | |
| `build_survival_panel(comb)` | per-interval table with mortality and fall events | |
| `diagnose_tracking(df_long)` | plot how long trees stay tracked | |
| `community_table(comb, panel)` | per site and Z\* band: canopy, shrub and snag shares, raw mortality and fall rates, annual probabilities | |
| `canopy_opening_recruitment(table)` | optional: shrub recruitment paced by canopy opening along the gradient | |
| `transition_matrix(table)` | annual Canopy / Shrub / Snag / Fallen transition probabilities, with recruitment as a source if present | |

## Development

```bash
git clone https://github.com/aidansbrown/Treedetect.git
cd Treedetect
uv sync
uv run pytest
```

The tests need no private data or weights; [`tests/README.md`](https://github.com/aidansbrown/Treedetect/blob/v1.0.0/tests/README.md) describes them.

## Citation

If you use Treedetect, please cite it:

> Brown, A. (2026). *Treedetect: detection, live/dead classification and multi-year tracking of individual trees in
> drone imagery of coastal forests* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25176795

```bibtex
@software{brown_treedetect,
  author    = {Brown, Aidan},
  title     = {Treedetect: detection, live/dead classification and multi-year tracking of individual trees in
               drone imagery of coastal forests},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0.0},
  doi       = {10.5281/zenodo.25176795},
  url       = {https://doi.org/10.5281/zenodo.25176795}
}
```

This DOI always resolves to the latest release; each release also has its own DOI on
[Zenodo](https://doi.org/10.5281/zenodo.25176795) (v1.0.0: 10.5281/zenodo.25176796). If you use the trained models,
please also cite them: https://doi.org/10.57967/hf/12385. [`CITATION.cff`](CITATION.cff) holds the metadata.

Riley Leff contributed to early versions of the code.

## License

[MIT](https://github.com/aidansbrown/Treedetect/blob/v1.0.0/LICENSE). The trained weights on Hugging Face use CC BY 4.0.

## AI Use Statement

Throughout the course of this project I have used LLM models to assist with coding and documentation. Through most of the project I only used AI to generate <50 lines of code at a time,
for general code generation and debugging. More recently Claude Code has been used to expand the scope of work, including adding tests and helping setup the package.

All AI generated code and text were reviewed and modified by me, and I take full responsibility for the final codebase.
