# Tests

One file per stage of the pipeline, in pipeline order. Everything runs on tiny synthetic rasters and tables
written to a temporary folder, so the quick suite needs no private data and no model weights.

| file | stage | what it pins down |
|---|---|---|
| `test_geometry.py` | 0 | IoU / IoMin box math shared by detection and tracking |
| `test_preprocessing.py` | 1 | 50 m patch size from the GSD, patch splitting, alpha-band removal (RGB order) |
| `test_detection.py` | 2 | the live/dead overlap resolution with stub models; the detector score thresholds (0.3 / 0.3); opt-in runs of the real detectors on the test crops |
| `test_coordref.py` | 3a | pixel boxes -> EPSG:32618 (and the y flip), CSV -> shapefile |
| `test_attributes.py` | 3b | elevation, canopy height, marsh distance, shrub class, Z* with the NAVD88 datums, FCC, `preprocess()` |
| `test_marsh.py` | 3c | the whole-box marsh rule on polygon and raster layers, whole-tree removal |
| `test_filters.py` | 3d | the per-detection filter rules (marsh, girdled plots, drawn areas, reviewed boxes) and their order |
| `test_pipeline.py` | 3 | `georeference_site_year` end to end: raw pixel boxes -> attributed, filtered crowns; the parallel runner |
| `test_tracking.py` | 4 | matching rules, recruits, wide -> long, file discovery, the `mn` 2021-2023 regression fixture |
| `test_transitions.py` | 5 | `build_combined_transitions` (exclusions, nodata clip, Z*, veg_class, salinity) and the survival panel (mortality, the stringent fall rule, first-death censoring) |
| `test_markov_tables.py` | 6 | `datageneration.py` regenerates the three committed Markov tables byte-for-byte |
| `test_cli.py` | CLI | `treedetect -h`, `treedetect georef` and `treedetect track` end to end |

## Running

```bash
uv run pytest                 # whole suite, ~30 s
uv run pytest -m "not slow"   # skip the two slower ones (tracker fixture, Markov tables)
uv run pytest tests/test_tracking.py -k synthetic   # one file, tests whose name contains "synthetic"
uv run pytest -x -vv          # stop at the first failure, show full diffs
```

The real-detector tests are opt-in because they take minutes and need the weights and the 120 m test crops:

```bash
TREEDETECT_MODELS=models TREEDETECT_TEST_DATA=newmodelruns/test uv run pytest -m weights
```

## Reading the output

- `.` passed, `s` skipped (a `needs_*` condition was not met), `x` expected failure, `F` failed.
- An `xfail` test (none at the moment) describes behaviour a planned change will alter. Mark it `strict`, so
  when the change lands pytest reports `XPASS` as a failure and the marker is removed in the same commit.
- `test_tracker_regression_mn_2021_2023` compares against `fixtures/mn_2021_2023_tracked_long.csv`, generated
  with the tracker at commit c8bb45d. If a deliberate change to the matching rules alters it, regenerate the
  fixture (the recipe is in the test's docstring) in the same commit and say so in the message.
- `test_markov_tables_reproduce` fails with "datageneration.py changed around: ..." when the script's header
  lines move; update the two anchor strings in the test.

## Adding a test

Put it in the file for its stage. Use `make_raster` / `box_df` from `conftest.py` for inputs, `tmp_path` for
outputs, and assert on values you can compute by hand (the synthetic rasters encode their row or column index
so the expected number is obvious). A test should fail for exactly one reason.
