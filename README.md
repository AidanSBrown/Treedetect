# Treedetect

**Treedetect** turns orthomosaic drone imagery of a coastal forest into individual,
georeferenced, tracked trees — each labeled **alive** or **standing‑dead**, measured,
and tracked across years. It was built for the [Gedan Lab](https://gedanlab.com/)'s
work on coastal tree mortality and the forest‑to‑marsh transition along the
Mid‑Atlantic coast, but the detection stack can also be applied to other forests.

The heart of the project is the [`Treedetect/`](Treedetect/) package: two DeepForest
detectors (one tuned for living crowns, one for standing‑dead snags), a crop
classifier that confirms each detection's live/dead state, a per‑tree attribute
extractor (elevation, canopy height, distance‑to‑marsh, salinity, crown area, canopy
greenness), and a multi‑year tracker that stitches yearly surveys into per‑tree life
histories.

---

## Example detections

![Live (green) and standing-dead (red) crown detections on a drone tile in Princess Anne, MD (2025)](docs/Mb_predictions.png)

*Live crowns (green) and standing-dead snags (red) detected on a drone tile — Princess Anne, MD (2025).*

![Live (green) and standing-dead (red) crown detections on a drone tile in Milford, DE (2026)](docs/milford_neck_predictions.png)

*The same dual-model detection at Milford Neck, DE (2026).*

![Live (green) and standing-dead (red) crown detections with semantic segmentation masks in Nassawadox, VA (2019)](docs/segmentexample.png)

*Detections with SAM crown-segmentation masks — Nassawadox, VA (2019).*

---

## How it works

```mermaid
flowchart LR
    A[Drone orthomosaic<br/>GeoTIFF] --> B[GSD normalization<br/>+ tiling<br/>gsd_tools / utils]
    B --> C[LiveModel<br/>DeepForest]
    B --> D[DeadModel<br/>DeepForest]
    C --> E[Merge boxes<br/>by IoU]
    D --> E
    E --> F[CropModel<br/>Alive / Dead]
    F --> G[Georeference<br/>coordref]
    G --> H[Per-tree attributes<br/>height · elevation · marsh dist ·<br/>salinity · crown area · canopy condition]
    H --> I[Multi-year tracking<br/>treetrack]
    I --> J[Transition / panel data<br/>→ downstream ecology analysis]
```

1. **Standardize the imagery.** [`gsd_tools.py`](Treedetect/gsd_tools.py) resamples every
   raster to a fixed **ground sample distance** and applies one global percentile
   stretch, so crowns always reach the detector at the pixel scale and radiometry it
   was trained on. Tiles are cut to fixed‑pixel patches.
2. **Detect twice.** [`liveanddeadmodels.py`](Treedetect/liveanddeadmodels.py) runs a
   **LiveModel** and a **DeadModel** (two single‑class DeepForest detectors) over the
   tile and merges their boxes. This split was necessary because class imbalances limited recall on dead trees with a combined model. 
3. **Confirm live/dead.** A **CropModel** classifier re‑examines each detected crown
   and assigns a stable `Alive` / `Dead` label, resolving disagreements between the Alive and Dead detectors.
4. **Georeference & measure.** [`coordref.py`](Treedetect/coordref.py) maps pixel boxes
   to real‑world coordinates; [`utils.py`](Treedetect/utils.py) attaches canopy height,
   elevation, distance‑to‑marsh, tidal index, salinity, and crown greenness to each tree.
5. **Track through time.** [`treetrack.py`](Treedetect/treetrack.py) matches the same
   individual across yearly surveys and emits per‑tree life histories and the
   alive→dead→fallen transition tables that feed the ecological modeling.

---

## The `Treedetect/` package

### Detection & models
| Module | What it does |
|---|---|
| [`liveanddeadmodels.py`](Treedetect/liveanddeadmodels.py) | Core detection. `LiveModel` and `DeadModel` (DeepForest single‑class crown detectors), and `MortalityPrediction`, which runs both on a tile, merges boxes by IoU, and uses a `CropModel` to label each crown **Alive/Dead**. Handles training, tiled prediction, and evaluation. |
| [`cropmodel.py`](Treedetect/cropmodel.py) | Builds, trains, and evaluates the **Alive/Dead crop classifier** (`CropModel`): creates train/val/test crop datasets from annotations and reports accuracy / confusion matrices. |
| [`main.py`](Treedetect/main.py) | Command‑line entry point (`predict`, `train`, `bigtrain`, `test`, `maskarea`, `gfform`). |

### Imagery preprocessing & georeferencing
| Module | What it does |
|---|---|
| [`gsd_tools.py`](Treedetect/gsd_tools.py) | **GSD normalization** (production patching): resample rasters to a fixed GSD, cut fixed‑pixel patches, apply a single global stretch. Also rescales *existing* annotation sets to a target GSD so scale can be tested without re‑annotating. |
| [`utils.py`](Treedetect/utils.py) | Workhorse utilities: raster tiling, Label‑Studio JSON → DeepForest CSV, CSV ↔ shapefile, alpha‑band handling, marsh/zone spatial filters, train/val splitting — **and** the per‑tree attribute pipeline below. |
| [`coordref.py`](Treedetect/coordref.py) | Georeferencing: pixel bounding boxes ↔ geographic coordinates, image bounds/size, and CRS transforms. |

### Per‑tree attribute extraction
| Module | What it does |
|---|---|
| [`utils.py`](Treedetect/utils.py) `preprocess()` | Chains the attribute extractors it's given rasters for — `getelevation` (DEM), `height_from_chm` (canopy height from CHM/DSM), `marsh_distance`, `add_fcc` (canopy condition) — then always adds `classify_shrub` (height → shrub vs. tree) and `z_elevation` (tidal index). Salinity is attached separately via `get_salinity` (interpolated raster). |
| [`fcc.py`](Treedetect/fcc.py) | **Forest canopy condition**: a synthetic‑greenness (VDVI/NDVI‑style) index per crown, calibrated to alive trees on the tile, to grade canopy health. |
| [`SAM.py`](Treedetect/SAM.py) | **Segment Anything** crown delineation — turns each box into a crown polygon and computes real‑world **crown area**. |
| [`segmentarea.py`](Treedetect/segmentarea.py) | Crown‑area entry point and a blind, stratified sampling workspace for QGIS ground‑truthing. |
| [`sameval.py`](Treedetect/sameval.py) | Validates SAM crown areas against ground‑truth shapefiles (area regression + spatial‑overlap metrics). |

### Multi‑year tracking
| Module | What it does |
|---|---|
| [`treetrack.py`](Treedetect/treetrack.py) | Matches individual trees across yearly detections (IoU + IoU‑min + KDTree anchor updating), converts wide → long, diagnoses tracking quality, and exports the per‑tree observation and **transition/event tables**. Includes a recruitment filter. |

### Evaluation, diagnostics & training helpers
| Module | What it does |
|---|---|
| [`diagnose_detector.py`](Treedetect/diagnose_detector.py) | Diagnoses *why* a detector scores differently across datasets — score histograms, precision/recall vs. threshold, and pixel‑intensity/size fingerprints. |
| [`evaluate_sweep.py`](Treedetect/evaluate_sweep.py) | Evaluates a directory of swept model checkpoints and tabulates recall/precision. |
| [`generate_splits.py`](Treedetect/generate_splits.py) | Generates repeatable random train/val splits (by image) for sweeps. |
| [`recruitment_review_pool.py`](Treedetect/recruitment_review_pool.py) | Builds a QGIS review pool for hand‑calibrating the recruitment filter against ground truth. |
| [`change.py`](Treedetect/change.py) | One‑off Label‑Studio JSON export → DeepForest annotation CSV. |

### Trained weights
Hosted on **Hugging Face**, not in the repo (too large for git) — see
[**Model weights**](#model-weights) for the download snippet. Two detector generations
(`oldmodels/` for 2019–2025, `currentmodels/` for 2026) plus a shared `cropmodel`
Alive/Dead classifier; Segment Anything is fetched separately.

---

## Installation

Uses [uv](https://docs.astral.sh/uv/) for dependency management. Python **3.12** is pinned in
[`pyproject.toml`](pyproject.toml); uv fetches a matching interpreter automatically if you don't have one.

```bash
# install uv once — https://docs.astral.sh/uv/getting-started/installation/
#   curl -LsSf https://astral.sh/uv/install.sh | sh      # or:  brew install uv

git clone <this-repo>
cd Treedetect
uv sync                       # builds .venv from uv.lock — exact, reproducible
```

Run anything inside the project env with `uv run` (no manual activation needed):

```bash
uv run python -c "import deepforest, rasterio, geopandas; print('env ok')"
uv run python your_script.py
# or activate the env directly:  source .venv/bin/activate
```

Key dependencies (see [`pyproject.toml`](pyproject.toml)): `deepforest`, `segment-anything`,
`rasterio` / `rasterstats`, `geopandas`, `laspy`, `albumentations`, `statsmodels`.

---

## Model weights

The trained weights are **not** in this repository (too large for git); they're hosted on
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
# swap in oldmodels/livemodel2.pth + oldmodels/deadmodel9.pth to reproduce 2019–2025 results
```

Segment Anything (`sam_vit_h.pth`, for optional crown-area masks) is **not** hosted here —
get the official checkpoint from the
[SAM repository](https://github.com/facebookresearch/segment-anything).

---

## Usage

### CLI

```bash
# See all commands
python Treedetect/main.py -h

# Detect trees on a tile → boxes as CSV (or an overlay image)
python Treedetect/main.py predict --image_path path/to/tile.tif --return_plot dataframe
python Treedetect/main.py predict --image_path path/to/tile.tif --return_plot image

# Train a detector (live or dead)
python Treedetect/main.py train --modeltype live \
    --csv_file train.csv --val_file val.csv --max_epochs 20 --batch_size 32

python Treedetect/main.py train --modeltype dead \
    --csv_file train_dead.csv --val_file val_dead.csv

# Compute crown areas (SAM) for a CSV of boxes
python Treedetect/main.py maskarea --image_path tile.tif --csv_path boxes.csv
```

### Python API — full dual‑model + classifier prediction

```python
from Treedetect.liveanddeadmodels import MortalityPrediction

predictor = MortalityPrediction(
    livemodel="models/2026_livemodel.pth",
    deadmodel="models/2026_deadmodel.pth",
    cropmodel="models/cropmodel.ckpt",
)

# Tiled prediction over a full orthomosaic → GeoDataFrame of labeled crowns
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

---

## Outputs

- **Per‑tree detections** — georeferenced boxes labeled `Alive` / `Dead`, with canopy
  height, elevation, tidal index (`z_elevation`), distance‑to‑marsh, salinity, crown
  area, and canopy‑condition score.
- **Crown polygons** — SAM‑delineated crowns with real‑world area (shapefile / GeoPackage).
- **Tracked life histories & transition tables** — each individual followed across
  years, with alive→dead→fallen events (the input to the ecological modeling).

## Downstream analysis

The tracked transition tables feed the ecotone / sea‑level‑rise modeling in
[`analysis/`](analysis/) — mortality and fall rates, shrub‑recruitment dynamics, and
forest‑to‑marsh Markov projections.

### Reproducible notebooks

The whole chain — **tile → predictions → tracked data → Markov model → figures** — is captured as
three runnable, documented Jupyter notebooks in [`analysis/final/code/`](analysis/final/code/), each
writing into the self‑contained [`analysis/final/`](analysis/final/) folder so the paper's results
reproduce end‑to‑end:

| Notebook | Does | Reads → Writes |
|---|---|---|
| [`tile_to_predictions.ipynb`](analysis/final/code/tile_to_predictions.ipynb) | The **detection** half: one orthomosaic tile → labeled, measured, georeferenced crowns. The `MortalityPrediction` detection API is shown as documentation (needs the HF weights); every executed cell reads the archived predictions, and the **elevation + tidal‑index** step is recomputed live from a site DEM. Runs top‑to‑bottom with no weights. | drone tile → `{site}_{year}_full.csv` |
| [`datageneration.ipynb`](analysis/final/code/datageneration.ipynb) | The **data pipeline**: cross‑year tracking (`treetrack.py`, gated `RUN_TRACKING`), the Milford Neck DEM‑gap elevation recovery, the survival panel + standing composition, and the **community‑rate Markov model** (GEE mortality, φ(Z\*) fall, canopy‑opening recruitment — with an in‑depth recruitment section). | `all_predictions_all_years.csv` / `*_tracked_trees.csv` → `combined_transitions_data.csv`, `analysis_modeling_panel.csv`, `markov_community_table.csv`, `markov_transition_matrix.csv`, `markov_rate_gee_coefficients.csv` |
| [`figuregeneration.ipynb`](analysis/final/code/figuregeneration.ipynb) | The **paper figures**, from the tables above (composition, hold‑out validation, Markov diagram + grid, shrub‑density drivers, rate ramps). Figures are saved and shown inline. | the CSVs above → `analysis/final/figures/*.png` |

The generated tables reproduce the working analysis outputs exactly (verified to numerical precision).
`analysis/final/data/` also archives `all_predictions_all_years.csv` — the truly‑raw, all‑sites,
all‑years detection table — as the provenance root.

**Zero‑setup script versions.** [`analysis/final/code/raw_files/`](analysis/final/code/raw_files/)
holds **PEP 723** (inline‑dependency) copies of all three notebooks — `tile_to_predictions.py`,
`datageneration.py`, `figuregeneration.py`. Each declares its own dependencies in a header comment, so
with [uv](https://docs.astral.sh/uv/) installed you can run any of them with no venv and no install:

```bash
uv run analysis/final/code/raw_files/figuregeneration.py   # builds an ephemeral env, runs, done
```

Same code as the notebooks (magics stripped, markdown kept as comments); handy for CI or a quick rerun.
