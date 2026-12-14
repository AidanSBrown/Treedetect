"""Per-detection filters applied to a site-year's crowns before tracking.

A *rule* is a dict with a ``kind``, a ``reason`` label written into the ``reason`` column, and the layer it
tests against. Rules are applied in order; a crown keeps the reason of the first rule that removes it.

Kinds:
  ``marsh``               whole bounding box inside mapped marsh (``marsh_flags``); live AND dead crowns, boxes
                          overhanging the marsh edge (edge trees) stay. ``layer`` = (path, kind, value): kind
                          ``"polygon"`` (any vector file) or ``"raster_eq"`` (marsh where pixel == value, e.g. a
                          distance-to-marsh raster with value 0 or a binary marsh raster with value 1).
  ``exclusion_from_year`` crown centre inside a polygon of ``layer`` (a vector file with an ``exclu_yr``
                          field) and ``year >= exclu_yr``: girdling and experimental plots.
  ``centre_within``       crown centre inside any polygon of ``layer``.
  ``box_exact``           the crown's box equals (to 3 decimals) a box in ``layer``: boxes deleted by hand in a
                          review of that flight's predictions.
  ``box_intersects``      the crown's box shares area (> 0) with a box or polygon in ``layer``: e.g. earlier-year
                          detections of a crown deleted in the reviewed flight.

Layers may be in any CRS: polygons are reprojected to the crowns' ``crs`` and raster points are transformed into
the raster's CRS.

Every rule takes an optional ``years`` (iterable of flight years it applies to; default all) and an optional
``query`` (a pandas query string evaluated on the layer's attribute table, e.g. ``"site == 'gi'"``).

Example (the Gedan Lab site-year filters):
    rules = [
        {"kind": "marsh", "reason": "marsh", "layer": ("pc_marsh.shp", "polygon", None)},
        {"kind": "exclusion_from_year", "reason": "girdled", "layer": "exclusions.shp"},
    ]
    flagged = filter_predictions(df, rules, year=2025)
    kept = flagged[flagged.kept]
"""

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from pyproj import CRS as ProjCRS
from pyproj import Transformer

CRS = "EPSG:32618"


def _raster_all(path, value, xs, ys, crs=CRS):
    """True where every (x, y) falls on a marsh pixel (pixel == value); False off the raster.

    The points are in ``crs``; they are transformed to the raster's CRS when the two differ."""
    with rasterio.open(path) as r:
        a = r.read(1)
        T = r.transform
        raster_crs = r.crs
    if raster_crs is not None and ProjCRS.from_user_input(crs) != ProjCRS.from_user_input(raster_crs.to_wkt()):
        to_raster = Transformer.from_crs(crs, raster_crs.to_wkt(), always_xy=True)
        n = len(xs[0])                                   # transform every point in one call, then split back
        tx, ty = to_raster.transform(np.concatenate([np.asarray(x, float) for x in xs]),
                                     np.concatenate([np.asarray(y, float) for y in ys]))
        xs = [tx[i * n:(i + 1) * n] for i in range(len(xs))]
        ys = [ty[i * n:(i + 1) * n] for i in range(len(ys))]
    out = np.ones(len(xs[0]), bool)
    for x, y in zip(xs, ys):
        col = np.floor((x - T.c) / T.a).astype(int)
        row = np.floor((y - T.f) / T.e).astype(int)
        ok = (row >= 0) & (row < a.shape[0]) & (col >= 0) & (col < a.shape[1])
        hit = np.zeros(len(x), bool)
        hit[ok] = a[row[ok], col[ok]] == value
        out &= hit
    return out


def marsh_flags(df, layer, crs=CRS):
    """Boolean array: True where the prediction's whole box lies inside marsh.

    ``df`` holds boxes in ``crs``. Raster layers test the four box corners and the centre (1 m marsh pixels vs
    ~2-10 m crowns)."""
    path, kind = layer[0], layer[1]
    d = df[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
    if kind == "polygon":
        g = gpd.read_file(path).to_crs(crs)
        marsh = shapely.union_all(shapely.make_valid(g.geometry.values))
        shapely.prepare(marsh)
        boxes = shapely.box(d[:, 0], d[:, 1], d[:, 2], d[:, 3])
        return shapely.within(boxes, marsh)
    if kind == "raster_eq":
        cx, cy = (d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2
        xs = [d[:, 0], d[:, 2], d[:, 0], d[:, 2], cx]
        ys = [d[:, 1], d[:, 1], d[:, 3], d[:, 3], cy]
        return _raster_all(path, layer[2], xs, ys, crs=crs)
    raise ValueError(kind)



def _centres(df):
    return ((df.xmin + df.xmax) / 2).to_numpy(float), ((df.ymin + df.ymax) / 2).to_numpy(float)


def _polygons(layer, crs, query=None):
    g = gpd.read_file(layer)
    g = g.to_crs(crs) if g.crs is not None else g.set_crs(crs)
    return g.query(query) if query else g


def _box_keys(xmin, ymin, xmax, ymax):
    b = np.column_stack([np.minimum(xmin, xmax), np.minimum(ymin, ymax), np.maximum(xmin, xmax), np.maximum(ymin, ymax)])
    return ["|".join(f"{v:.3f}" for v in row) for row in b]


def _boxes(df):
    d = df[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
    return shapely.box(np.minimum(d[:, 0], d[:, 2]), np.minimum(d[:, 1], d[:, 3]),
                       np.maximum(d[:, 0], d[:, 2]), np.maximum(d[:, 1], d[:, 3]))


def rule_hits(df, rule, year=None, crs=CRS):
    """Boolean array: True where ``rule`` removes the crown."""
    kind = rule["kind"]
    years = rule.get("years")
    if years is not None and year not in set(years):
        return np.zeros(len(df), dtype=bool)
    query = rule.get("query")
    if kind == "marsh":
        return np.asarray(marsh_flags(df, rule["layer"], crs=crs), dtype=bool)
    if kind == "exclusion_from_year":
        if year is None:
            raise ValueError("exclusion_from_year needs the flight year")
        ex = _polygons(rule["layer"], crs, query)
        cx, cy = _centres(df)
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(cx, cy), crs=crs)
        hit = gpd.sjoin(pts, ex[["exclu_yr", "geometry"]], predicate="within", how="left")
        first_year = hit.groupby(hit.index)["exclu_yr"].min().reindex(range(len(df))).to_numpy(float)
        return np.isfinite(first_year) & (year >= np.nan_to_num(first_year, nan=np.inf))
    if kind == "centre_within":
        area = shapely.union_all(shapely.make_valid(_polygons(rule["layer"], crs, query).geometry.values))
        cx, cy = _centres(df)
        return np.asarray(shapely.within(shapely.points(cx, cy), area), dtype=bool)
    if kind == "box_exact":
        g = _polygons(rule["layer"], crs, query)
        b = g.geometry.bounds
        keys = set(_box_keys(b.minx.to_numpy(), b.miny.to_numpy(), b.maxx.to_numpy(), b.maxy.to_numpy()))
        d = df[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        return np.array([k in keys for k in _box_keys(d[:, 0], d[:, 1], d[:, 2], d[:, 3])], dtype=bool)
    if kind == "box_intersects":
        g = _polygons(rule["layer"], crs, query)
        if len(g) == 0:
            return np.zeros(len(df), dtype=bool)
        boxes = _boxes(df)
        tree = shapely.STRtree(g.geometry.values)
        qi, gi = tree.query(boxes, predicate="intersects")
        shares_area = shapely.area(shapely.intersection(boxes[qi], g.geometry.values[gi])) > 0
        hit = np.zeros(len(df), dtype=bool)
        hit[np.unique(qi[shares_area])] = True
        return hit
    raise ValueError(f"unknown rule kind {kind!r}")


def filter_predictions(df, rules, year=None, crs=CRS):
    """Return a copy of ``df`` with ``reason`` ('' = kept) and ``kept`` columns from the rules, in order."""
    out = df.reset_index(drop=True).copy()
    reason = np.full(len(out), "", dtype=object)
    for rule in rules:
        hit = rule_hits(out, rule, year=year, crs=crs) & (reason == "")
        reason[hit] = rule["reason"]
    out["reason"] = reason
    out["kept"] = reason == ""
    return out


def filter_counts(flagged):
    """{reason: n} for a frame returned by filter_predictions (kept crowns under 'kept')."""
    counts = flagged["reason"].value_counts().to_dict()
    counts["kept"] = counts.pop("", 0)
    return {k: int(v) for k, v in counts.items()}


