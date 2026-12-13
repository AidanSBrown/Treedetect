"""Per-detection filters applied to a site-year's crowns before tracking.

A *rule* is a dict with a ``kind``, a ``reason`` label written into the ``reason`` column, and the layer it
tests against. Rules are applied in order; a crown keeps the reason of the first rule that removes it.

Kinds:
  ``marsh``               whole bounding box inside mapped marsh (``Treedetect.marsh.marsh_flags``); live AND
                          dead crowns, boxes overhanging the marsh edge stay. ``layer`` = (path, kind, value).
  ``exclusion_from_year`` crown centre inside a polygon of ``layer`` (a vector file with an ``exclu_yr``
                          field) and ``year >= exclu_yr``: girdling and experimental plots.
  ``centre_within``       crown centre inside any polygon of ``layer``.
  ``box_exact``           the crown's box equals (to 3 decimals) a box in ``layer``: boxes deleted by hand in a
                          review of that flight's predictions.
  ``box_intersects``      the crown's box shares area (> 0) with a box or polygon in ``layer``: e.g. earlier-year
                          detections of a crown deleted in the reviewed flight.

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
import shapely

from .marsh import marsh_flags

CRS = "EPSG:32618"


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


