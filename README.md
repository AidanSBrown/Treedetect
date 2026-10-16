# Treedetect

**Treedetect** turns orthomosaic drone imagery of a coastal forest into individual, georeferenced, tracked trees — each labeled **alive** or **dead**, with additional attributes such as canopy height, elevation. It was built for the [Gedan Lab](https://gedanlab.com/)'s work on coastal tree mortality and the forest‑to‑marsh transition along the Mid‑Atlantic coast, but this pipeline can also be applied to other forests and mortality events, such as fire or drought

The main usable product of this project is the [`Treedetect`](src/Treedetect/) package, which lets a user combine two custom trained [Deepforest](https://github.com/weecology/deepforest)
models (one tuned for living crowns, one for standing‑dead snags) with a crop classifier that confirms each detection's live/dead state, resolving model overlapping predictions. There are additional tools that extract useful abiotic and biotic information (elevation, canopy height, distance‑to‑marsh, salinity, crown area, canopy
greenness), as well a multi‑year tracker that converts yearly surveys into per‑tree tracked life histories.

---

## Example detections

![Live (green) and standing-dead (red) crown detections on a drone tile in Princess Anne, MD (2025)](docs/Mb_predictions.jpg)

*Live crowns (green) and standing-dead snags (red) detected on a drone tile — Princess Anne, MD (2025).*


![Live (green) and standing-dead (red) crown detections on a drone tile in Milford, DE (2026)](docs/milford_neck_predictions.jpg)

*The same dual-model detection at Milford Neck, DE (2026).*


![Live (green) and standing-dead (red) crown detections with semantic segmentation masks in Nassawadox, VA (2019)](docs/segmentexample.jpg)

*Detections with [SAM](https://github.com/facebookresearch/segment-anything) crown-segmentation masks — Nassawadox, VA (2019).*

---

## How it works

1. **Preprocessing.** [`utils.py`](src/Treedetect/utils.py)'s `patch_size_from_raster` /
   `split_raster_into_patches` read each raster's GSD and cut patches at a fixed **50 m
   real‑world extent** (`ceil(50 / gsd)` px), so patches are read at a consistent real-world size between training, testing, detection.
2. **Two Models** [`liveanddeadmodels.py`](src/Treedetect/liveanddeadmodels.py) runs a **LiveModel** and a **DeadModel** (two single‑class DeepForest detectors) over the
   tile and merges their predictions into one csv. This live/dead model split was necessary because class imbalances limited recall on dead trees in a combined model. 
3. **Confirm live/dead.** A **CropModel** classifier is applied to the box of an overlapping live and dead prediction, keeping that of the class it determines. This resolves much of the disagreement between the Alive and Dead detectors.
4. **Georeference & measure.** [`coordref.py`](src/Treedetect/coordref.py) maps pixel boxes
   to real‑world coordinates; [`utils.py`](src/Treedetect/utils.py) can attatch canopy height,
   elevation, distance‑to‑marsh, tidal index, salinity, and crown greenness to each tree.
5. **Track through time.** [`treetrack.py`](src/Treedetect/treetrack.py) matches the same
   individual across yearly surveys, giving per‑tree life histories and transition tables that inform ecological modeling.

---

## The `Treedetect` package

### Detection & models
| Module | Function |
|---|---|
| [`liveanddeadmodels.py`](src/Treedetect/liveanddeadmodels.py) | Core detection. `LiveModel` and `DeadModel` (DeepForest single‑class crown detectors), and `MortalityPrediction`, which runs both on a tile, merges boxes by IoU, and uses a `CropModel` to label each crown **Alive/Dead**. Handles training, tiled prediction, and evaluation. |
| [`cropmodel.py`](src/Treedetect/cropmodel.py) | Builds, trains, and evaluates the **Alive/Dead crop classifier** (`CropModel`): creates train/val/test crop datasets from annotations and reports accuracy / confusion matrices. |
| [`main.py`](src/Treedetect/main.py) | Command‑line entry point (`predict`, `georef`, `run`, `train`, `sam`, `track`, `evaluate`). See CLI section. |
| [`config/`](src/Treedetect/config/) | The DeepForest configs of the live and dead detectors (score threshold 0.3), shipped inside the package. |

### Imagery preprocessing & georeferencing
| Module | Function |
|---|---|
| [`utils.py`](src/Treedetect/utils.py) | Main utilities: **raster tiling at a fixed 50 m real‑world patch extent** (`patch_size_from_raster` / `split_raster_into_patches`). Label‑Studio JSON → DeepForest CSV, CSV --> shapefile, ortho alpha‑band handling, marsh/zone spatial filters, train/val splitting — **and** the per‑tree attribute pipeline below. |
| [`coordref.py`](src/Treedetect/coordref.py) | Georeferencing: pixel bounding boxes --> geographic coordinates, image bounds/size, and CRS transforms. |
| [`filters.py`](src/Treedetect/filters.py) | Per‑detection filters applied before tracking, as an ordered list of rules: whole‑box marsh (polygon or raster layer), girdled / experimental plots from a year, crowns inside drawn areas, boxes deleted in a manual review and their earlier‑year detections. |
| [`pipeline.py`](src/Treedetect/pipeline.py) | `georeference_site_year`: one flight from raw pixel boxes to a georeferenced, attributed, filtered crown table (the step between `predict` and `track`); `run_site_years` runs flights in parallel. |
| [`runconfig.py`](src/Treedetect/runconfig.py) | Reads a TOML run config (sites, datums, rasters, marsh layers, flights, extra rules) for `treedetect run`; template in [`config/sites_template.toml`](config/sites_template.toml). |
| [`sites.py`](src/Treedetect/sites.py) | The study sites' tidal datums (NAVD88) and site‑max salinity, the one copy used by `z_elevation`. |

### Per‑tree attribute extraction
| Module | Function |
|---|---|
| [`utils.py`](src/Treedetect/utils.py) `preprocess()` | Uses multiple attribute extractor functions at once — `getelevation` (DEM), `height_from_chm` (canopy height from CHM/DSM), `marsh_distance`, `add_fcc` (canopy condition) — then always adds `classify_shrub` (height --> shrub vs. tree) and `z_elevation` (tidal index). Salinity is attached separately via `get_salinity` (if there is an interpolated salinity raster). |
| [`fcc.py`](src/Treedetect/fcc.py) | **Forest canopy condition**: a synthetic‑greenness cover (VDVI/NDVI‑style) index per crown, calibrated to alive trees on the tile, to grade canopy health. |
| [`SAM.py`](src/Treedetect/SAM.py) | **Segment Anything** crown delineation — generates a segmented crown for each tree based on its bounding box. Uses earlier and lighter version of SAM then SAM3. Computes crown area in m. |

### Multi‑year tracking
| Module | Function |
|---|---|
| [`treetrack.py`](src/Treedetect/treetrack.py) | Matches individual trees across yearly detections (IoU + IoU‑min + KDTree anchor updating), converts wide → long, diagnoses tracking quality, and exports the per‑tree observation and **transition/event tables**. Includes a recruitment filter. |

### Evaluation, diagnostics & training helpers
| Module | Function |
|---|---|
| [`evaluate_sweep.py`](src/Treedetect/evaluate_sweep.py) | Evaluates a directory of swept model checkpoints and tabulates recall/precision. |
| [`generate_splits.py`](src/Treedetect/generate_splits.py) | Generates repeatable random train/val splits (by image) for sweeps. |

### Trained weights
Model weights (usable model paths) are hosted on **Hugging Face** — see
[**Model weights**](#model-weights) for information about download/use. Two detector generations
(`oldmodels/` for 2019–2025, and an improved `currentmodels/` for 2026). Includes the `cropmodel`
Alive/Dead classifier.

---

## Installation

### Use the package (PyPI)

If you just want the tools and the `treedetect` CLI, install from PyPI:

```bash
pip install treedetect
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv pip install treedetect      # into the currently active environment
uv add treedetect              # add it as a dependency of your own uv project
uv tool install treedetect     # install just the `treedetect` CLI, in its own isolated env
```

Then `import Treedetect` (note the capital **T** — the install name is `treedetect`, the import name is
`Treedetect`) or run `treedetect --help`. Needs Python **3.12**.

### Develop / reproduce the analysis

To alter the code or re‑run worklfow notebooks, clone the repo and let [uv](https://docs.astral.sh/uv/)
build the locked env. Python **3.12** is pinned in [`pyproject.toml`](pyproject.toml); uv fetches a
matching interpreter automatically if you don't have one.

```bash
# install uv once — https://docs.astral.sh/uv/getting-started/installation/
#   curl -LsSf https://astral.sh/uv/install.sh | sh      # or:  brew install uv

git clone https://github.com/aidansbrown/Treedetect.git
cd Treedetect
uv sync                       # builds .venv from uv.lock (package + dev + workflow groups)
```

Run anything inside the project env with `uv run`:

```bash
uv run python -c "import deepforest, rasterio, geopandas; print('env ok')"
uv run python your_script.py
# or activate the env directly:  source .venv/bin/activate
```

### Tests

```bash
uv run pytest            # the whole suite, ~1 min, no private data or weights needed
uv run ruff check src tests
```

One test file per pipeline stage; [`tests/README.md`](tests/README.md) explains how to run, read and extend
them, and how to opt in to the real-detector tests with local weights.

Key dependencies (see [`pyproject.toml`](pyproject.toml)): `deepforest`, `segment-anything`,
`rasterio` / `rasterstats`, `geopandas`, `laspy`, `albumentations`, `statsmodels`.

---

## Model weights

The trained weights are not in this repository. They're hosted on
**Hugging Face** at [`aidansbrown/coastaltreemodels`](https://huggingface.co/aidansbrown/coastaltreemodels). Two detector **generations** are provided so results
are reproducible — **v1** (`oldmodels/`) was used on 2019–2025 imagery, **v2**
(`currentmodels/`) on 2026 — with a shared crop classifier:

```
currentmodels/2026_livemodel.pth   # v2 live  (2026)
currentmodels/2026_deadmodel.pth   # v2 dead  (2026)
oldmodels/livemodel2.pth           # v1 live  (2019–2025)
oldmodels/deadmodel9.pth           # v1 dead  (2019–2025)
crop/cropmodel.ckpt                # Alive/Dead classifier (both)
```

Download with `huggingface_hub` (already a dependency); `hf_hub_download` returns a local
path to each file that you hand straight to `MortalityPrediction`:

```python
from huggingface_hub import hf_hub_download
from Treedetect.liveanddeadmodels import MortalityPrediction

REPO = "aidansbrown/coastaltreemodels"        

live = hf_hub_download(REPO, "currentmodels/2026_livemodel.pth")
dead = hf_hub_download(REPO, "currentmodels/2026_deadmodel.pth")
crop = hf_hub_download(REPO, "crop/cropmodel.ckpt")

predictor = MortalityPrediction(livemodel=live, deadmodel=dead, cropmodel=crop)
```

Segment Anything (`sam_vit_h.pth`, for optional crown-area masks) is not hosted here —
get the official checkpoint from the
[SAM repository](https://github.com/facebookresearch/segment-anything).

---

## Usage

### CLI

```bash
# See all commands
uv run treedetect -h

# Detect trees on a tile → labeled boxes CSV  (weights auto-download from Hugging Face)
uv run treedetect predict --image_path path/to/tile.tif
uv run treedetect predict --image_path path/to/tile.tif --plot     # also save an overlay image

# Train a detector (live or dead) → .pth under <output_dir>/models
uv run treedetect train --modeltype live --csv_file train.csv --val_file val.csv
uv run treedetect train --modeltype dead --csv_file train_dead.csv --val_file val_dead.csv

# Crown areas + mask shapefile for a predictions CSV (SAM)
uv run treedetect sam --csv_path predictions.csv --image_path tile.tif

# Georeference one flight's predictions and attach elevation, height, Z*, marsh distance, then filter
uv run treedetect georef --raw tile_predictions.csv --image_path tile.tif --site pc --year 2025 \
    --dem pc_dem.tif --chm pc_2025_dsm.tif --dtm pc_dtm.tif --msl 0.077 --mhw 0.633 \
    --marsh pc_marsh.shp --exclusions exclusions.shp --output pc_2025_full.csv

# Track trees across years ({site}_YYYY_full.csv under each site subfolder)
uv run treedetect track --base_dir path/to/full_data_out

# The whole thing for many sites and years from one config (copy config/sites_template.toml)
uv run treedetect run --config sites.toml --steps predict,georef,track

# Box recall / precision of a detector against test annotations
uv run treedetect evaluate --modeltype live --model models/livemodel.pth --testfile test.csv
```

### Running the dual‑model prediction in python

```python
from Treedetect.liveanddeadmodels import MortalityPrediction

predictor = MortalityPrediction(
    livemodel="models/2026_livemodel.pth",
    deadmodel="models/2026_deadmodel.pth",
    cropmodel="models/cropmodel.ckpt",
)

# Tiled prediction over a full orthomosaic → Pandas df of labeled crowns
trees = predictor.predict(tile_path="path/to/orthomosaic.tif")
```

### Attributes & tracking

```python
from Treedetect.utils import preprocess
from Treedetect.treetrack import discover_site_files, process_site

# Attach elevation, canopy height, marsh distance, tidal index, shrub class to a tile's boxes
preprocess(csv="site_2024_boxes.csv", chm_path="chm.tif", dem="dem.tif", site="pc")

# Match individuals across yearly surveys → per-tree life histories (long format)
site_files = discover_site_files("full_data_out/")          # {site: {year: csv}}
site_id, out_path, n = process_site("pc", site_files["pc"], output_dir="tracked/")
# → writes tracked/pc_tracked_trees.csv
```

### Geotagging trees only

```python
from Treedetect.coordref import geo_convert

geotrees = geo_convert(csv = "pixel_predictions", image_path = "path/to/ortho.tif") # Note this function can take df or csv
```

### Tree tracking

You can track trees across multiple years of imagery with the `track_trees` function.

```python
from Treedetect.treetrack import track_trees, convert_wide_to_long

files = ["data/mn_2021.csv",
         "data/mn_2022.csv",
         "data/mn_2023.csv"]

tracked_df = track_trees(site_prefix = "mn", yearly_files = files, iou_threshold=0.3) # --> One row per tree

longdf = convert_wide_to_long(tracked_df) # --> One row per tree year for future use
```
See jupyter notebooks and PEP 723 files for more tutorials.

---

## Outputs

- **Per‑tree detections** — georeferenced boxes labeled `Alive` / `Dead`, with canopy
  height, elevation, tidal index (`z_elevation`), distance‑to‑marsh, salinity, crown
  area, and canopy‑condition score.
- **Crown polygons** — SAM‑delineated crowns with real area (shapefile / GeoPackage).
- **Tracked life histories & transition tables** — each individual followed across
  years, with alive→dead→fallen events (the input to the ecological modeling).

## Downstream analysis

The tracked transition tables feed the ecotone / sea‑level‑rise modeling in
[`workflow/`](workflow/) — mortality and fall rates, shrub‑recruitment dynamics, and the
forest‑to‑marsh Markov model of the paper.

### Reproducible notebooks

The whole chain — **tile → predictions → tracked data → Markov model → figures** — is captured as
three runnable, documented Jupyter notebooks in [`workflow/code/jupyter/`](workflow/code/jupyter/), each
writing into the self‑contained [`workflow/`](workflow/) folder so the paper's results
reproduce end‑to‑end:

| Notebook | Does | Reads → Writes |
|---|---|---|
| [`tile_to_predictions.ipynb`](workflow/code/jupyter/tile_to_predictions.ipynb) | The **detection** half: one orthomosaic tile → labeled, measured, georeferenced crowns. The `MortalityPrediction` detection API is shown as documentation (needs the HF weights); every executed cell reads the archived predictions, and the **elevation + tidal‑index** step is recomputed live from a site DEM. Runs top‑to‑bottom with no weights. | drone tile → `{site}_{year}_full.csv` |
| [`datageneration.ipynb`](workflow/code/jupyter/datageneration.ipynb) | The **data pipeline**: a one‑site cross‑year **tracking demo** (`treetrack.py`, `testrun` gate), the analysis inputs rebuilt from the tracked stems by `build_combined_transitions` / `build_survival_panel` (gated `REGENERATE_FROM_RAW`), and the **community‑rate Markov model** (GEE mortality, φ(Z\*) fall, canopy‑opening recruitment — with an in‑depth recruitment section). Defaults to the committed CSVs, so it runs with no private data. | `workflow/data/yearly/*` + `*_tracked_trees.csv` → `combined_transitions_data.csv`, `analysis_modeling_panel.csv`, `markov_community_table.csv`, `markov_transition_matrix.csv`, `markov_rate_gee_coefficients.csv` |
| [`figuregeneration.ipynb`](workflow/code/jupyter/figuregeneration.ipynb) | The **paper figures**, from the tables above (composition, hold‑out validation, Markov diagram + grid, shrub‑density drivers, rate ramps). Figures are saved and shown inline. | the CSVs above → `workflow/figures/*.png` |

The generated tables reproduce the working analysis outputs.
`workflow/data/` also holds `all_predictions_all_years.csv` — the raw, all‑sites,
all‑years detections.

**Zero‑setup versions.** [`workflow/code/pep723/`](workflow/code/pep723/)
holds **PEP 723** (inline‑dependency) copies of all three notebooks — `tile_to_predictions.py`,
`datageneration.py`, `figuregeneration.py`. Each declares its own dependencies in a header comment, so
with [uv](https://docs.astral.sh/uv/) installed you can run any of them with no venv and no install:

```bash
uv run workflow/code/pep723/figuregeneration.py   # builds an ephemeral env, runs, done
```

Same code as the notebooks with markdown kept as comments; handy for CI or a quick rerun.

### Private site data

The committed CSVs in `workflow/data/` are enough to rerun the Markov model and every figure. Steps that start
from the rasters (detection, georeferencing, the marsh filter, rebuilding the tables from raw predictions, and
the regional projection's land-cover steps) need the private site data: orthomosaics, DEMs, canopy-height
rasters and marsh layers, organised by site (`Brownsville/`, `Money_Stump/`, `Monie_Bay/`, `Goodwin_Island/`,
`Milford_Neck/`, `Site_overview/`, `Tiles/`). Point the scripts at that folder in either of two ways:

```bash
export TREEDETECT_GEOSPATIAL=/path/to/geospatial    # read by workflow/, regional_projection/ and `treedetect run`
```

```bash
ln -s /path/to/geospatial geospatial                # or a link at the repo root (git-ignored)
```

`regional_projection/` also reads the NOAA tide-gauge dataset from a sibling checkout,
`../noaa-midatlantic-tides`.

---

## Citation

If you use Treedetect, please cite the archived release. [`CITATION.cff`](CITATION.cff) holds the metadata
(GitHub shows a "Cite this repository" button for it), and every GitHub release is archived on Zenodo with
its own DOI.

## License

[MIT](LICENSE). The trained weights on Hugging Face are released with their own model card.
