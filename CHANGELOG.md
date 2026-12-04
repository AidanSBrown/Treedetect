# Changelog

## 1.0.0 (2026-10-16)

First public release, the version behind the paper's 2026 one-detector analysis. Site `pc` is named Phillips Creek.

### Added
- `treedetect georef` and `Treedetect.pipeline.georeference_site_year`: one flight from raw pixel boxes to a
  georeferenced, attributed, filtered crown table; `run_site_years` runs flights in parallel.
- `Treedetect.filters`: per-detection filter rules (whole-box marsh on polygon or raster layers, girdled /
  experimental plots from a year, drawn areas, boxes deleted in a manual review and their earlier detections).
- `treedetect run --config sites.toml` and `Treedetect.runconfig`: a whole multi-site, multi-year run
  (predict, georef, track) from one TOML file; template in `config/sites_template.toml`.
- `Treedetect.sites`: the study sites' NAVD88 tidal datums and site-max salinity.
- `liveanddeadmodels.resolve_overlaps`: the live/dead overlap resolution as a function.
- A pytest suite covering every pipeline stage (`tests/`), ruff configuration, GitHub Actions CI.

### Changed
- `treetrack.track_trees`, `coordref.geo_convert` and the overlap resolution are vectorised (the tracker went
  from 56 s to 0.2 s on three Milford Neck flights) with identical output.
- The crop classifier now receives RGB crops, as it was trained; it used to swap the channels to BGR.
- `height_from_chm` and `marsh_distance` return NaN off the raster, on nodata and on the undeclared float32
  nodata sentinel (they returned 0 or the sentinel); `classify_shrub` labels a missing height `unknown`.
- `z_elevation` and `preprocess` accept `datums={site: (MSL, MHW)}`.
- The DeepForest configs ship inside the package, so an installed wheel can build the detectors.
- Dependencies trimmed to what the package imports: `transformers`, `laspy`, `einops`, `statsmodels`, `requests`
  and `jupyter` dropped.

### Removed
- The paper's analysis workflow and the regional projection: the repository holds the package, its tests and a
  small example dataset (`examples/`). `change.py`, `recruitment_review_pool.py`, `utils.merge_all_predictions`
  and personal paths are gone.
