"""The Gedan Lab study sites: ids, names, tidal datums and site-max salinity.

Datums are the 2021-2025 mean MSL and MHW at each site's NOAA gauge, converted to NAVD88 (the vertical datum of
the site DEMs) with the gauge's published 1983-2001 MSL-NAVD88 offset. Z* = (elevation - MSL) / (MHW - MSL).
ms, mb and di share one gauge (Bishops Head), so their datums are identical by design. mn uses Lewes.
This is the one place these numbers live in the package; the paper's workflow/ scripts carry their own copy.
"""

SITES = {
    "pc": "Brownsville (Nassawadox, VA)",
    "gi": "Goodwin Island (VA)",
    "ms": "Money Stump (MD)",
    "mb": "Monie Bay (MD)",
    "mn": "Milford Neck (DE)",
    "di": "Deal Island (MD; hold-out, 2026 only)",
}

# (MSL, MHW) in metres NAVD88
DATUMS = {
    "pc": (0.077, 0.633),
    "ms": (0.112, 0.371),
    "mb": (0.112, 0.371),
    "di": (0.112, 0.371),
    "mn": (0.065, 0.648),
    "gi": (0.099, 0.438),
}

# MHHW (m NAVD88), kept for the legacy z_elevation table
MHHW = {"pc": 0.739, "ms": 0.421, "mb": 0.421, "mn": 0.779, "gi": 0.497}

# site-max salinity (ppt), the community model's salinity covariate
SALMAX = {"pc": 23.0, "ms": 11.9, "mb": 9.5, "gi": 5.48, "mn": 3.727}

TRACKED_SITES = ["mn", "gi", "mb", "ms", "pc"]   # fresh -> salt; di has one flight and is never tracked
