# Examples

| file | what it shows |
|---|---|
| [`track_milford_neck.py`](track_milford_neck.py) | Tracking crowns across three flights, the survival panel, annual mortality, and the Markov community table and transition matrix, from the example data. Runs in seconds with no weights or rasters. |
| [`data/`](data/) | Three flights of Milford Neck, Delaware (2021–2023): georeferenced crowns labelled Alive or Dead, with elevation, canopy height and Z\*, as `treedetect georef` writes them. |

```bash
uv run python examples/track_milford_neck.py
```

Detection itself needs an orthomosaic and the trained weights; see the README for `treedetect predict`.
