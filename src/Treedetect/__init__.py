"""Treedetect — detect, classify, measure, and track coastal trees from drone imagery."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("treedetect")    # single source of truth: pyproject.toml
except PackageNotFoundError:                # running from a source tree that is not installed
    __version__ = "unknown"
