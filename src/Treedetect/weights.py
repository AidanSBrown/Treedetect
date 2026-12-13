"""The published model weights: the 2026 live and dead detectors and the alive/dead crop classifier.

They live on Hugging Face at ``aidansbrown/coastaltreemodels`` (DOI 10.57967/hf/12385, CC BY 4.0) and are cached
locally by ``huggingface_hub`` after the first download (~540 MB for the three files).
"""

REPO = "aidansbrown/coastaltreemodels"
DOI = "10.57967/hf/12385"
FILES = {"live": "currentmodels/2026_livemodel.pth",
         "dead": "currentmodels/2026_deadmodel.pth",
         "crop": "crop/cropmodel.ckpt"}


def download(kind):
    """Local path of one published weight file (``"live"``, ``"dead"`` or ``"crop"``), downloading it if needed.

    Raises huggingface_hub's errors (e.g. ``LocalEntryNotFoundError`` when offline with no cached copy)."""
    if kind not in FILES:
        raise ValueError(f"unknown weights {kind!r}; choose from {sorted(FILES)}")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, FILES[kind])
