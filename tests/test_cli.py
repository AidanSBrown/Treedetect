"""The `treedetect` command line: parser, help, and the `track` subcommand end to end."""

import subprocess
import sys

import pandas as pd
import pytest
from conftest import REPO

from Treedetect.main import build_parser, main


def test_help_lists_every_subcommand(capsys):
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["-h"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("predict", "georef", "train", "sam", "track", "evaluate"):
        assert cmd in out


def test_no_subcommand_prints_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["treedetect"])
    main()
    assert "usage: treedetect" in capsys.readouterr().out


def test_track_subcommand(yearly_site, tmp_path, monkeypatch):
    base = str(tmp_path)  # yearly_site wrote aa_{year}_full.csv here
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["treedetect", "track", "--base_dir", base, "--output_dir", str(out)])
    main()
    df = pd.read_csv(out / "aa_tracked_trees.csv")
    assert len(df) == 7 and df.tree_id.nunique() == 3


def test_georef_subcommand(tmp_path, rgb_tile, dem, monkeypatch, capsys):
    from conftest import box_df
    raw = tmp_path / "raw.csv"
    box_df([(40, 10, 44, 14)], label="Alive", score=0.9).to_csv(raw, index=False)
    out = tmp_path / "x_2025_full.csv"
    monkeypatch.setattr(sys, "argv", ["treedetect", "georef", "--raw", str(raw), "--image_path", rgb_tile, "--site", "x",
                                      "--year", "2025", "--dem", dem, "--msl", "0", "--mhw", "2", "--output", str(out)])
    main()
    df = pd.read_csv(out)
    assert len(df) == 1 and df.z_elevation.iloc[0] == pytest.approx(1.5) and "kept" in capsys.readouterr().out


def test_track_unknown_site(yearly_site, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["treedetect", "track", "--base_dir", str(tmp_path), "--site", "zz"])
    main()
    assert "not found" in capsys.readouterr().out


def test_module_entry_point():
    r = subprocess.run([sys.executable, "-m", "Treedetect.main", "-h"], capture_output=True, text=True, check=False,
                       env={"PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0 and "predict" in r.stdout


def test_run_georef_and_track_from_config(tmp_path, rgb_tile, dem, monkeypatch, capsys):
    """`treedetect run --steps georef,track` on a two-flight config with raw predictions already in place."""
    from conftest import box_df
    out = tmp_path / "out"
    for year in (2024, 2025):
        raw = out / "predictions" / "raw" / f"aa_{year}_raw.csv"
        raw.parent.mkdir(parents=True, exist_ok=True)
        box_df([(40, 10, 44, 14), (60, 30, 64, 34)], label=["Alive", "Dead"], score=0.9).to_csv(raw, index=False)
    cfg = tmp_path / "sites.toml"
    cfg.write_text(f'''
[paths]
geo = "{tmp_path}"
out = "{out}"
[sites.aa]
datums = [0.0, 2.0]
dem = "{dem}"
[[flights]]
site = "aa"
year = 2024
ortho = "{rgb_tile}"
[[flights]]
site = "aa"
year = 2025
ortho = "{rgb_tile}"
''')
    monkeypatch.setattr(sys, "argv", ["treedetect", "run", "--config", str(cfg), "--steps", "georef,track", "--workers", "1"])
    main()
    full = pd.read_csv(out / "predictions" / "full" / "aa" / "aa_2025_full.csv")
    assert len(full) == 2 and full.z_elevation.round(3).tolist() == [1.5, 4.0]   # DEM rows 3 and 8, datums (0, 2)
    tracked = pd.read_csv(out / "tracked" / "aa_tracked_trees.csv")
    assert tracked.tree_id.nunique() == 2 and len(tracked) == 4           # both crowns matched across the two years
    assert (out / "georef_log.csv").exists() and "tracked rows" in capsys.readouterr().out


def test_configs_ship_inside_the_package():
    """The DeepForest configs load from the installed package, not from a repo-relative path."""
    import os

    from Treedetect.liveanddeadmodels import _cfg
    assert os.path.exists(_cfg("livemodelconfig.yml")) and "Treedetect" in _cfg("deadmodelconfig.yml")


def test_version_matches_pyproject():
    import tomllib

    import Treedetect
    with open(REPO / "pyproject.toml", "rb") as f:
        assert Treedetect.__version__ == tomllib.load(f)["project"]["version"]


def test_weight_download_failure_is_one_clear_line(monkeypatch):
    """A refused or offline download ends in a one-line message naming the flag, not a traceback."""
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    from Treedetect.main import _resolve_weight

    def offline(*a, **k):
        raise LocalEntryNotFoundError("offline")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(SystemExit) as e:
        _resolve_weight("crop", None)
    assert "could not download the crop weights" in str(e.value) and "--cropmodel" in str(e.value)
    with pytest.raises(SystemExit) as e:
        _resolve_weight("live", "/no/such/live.pth")
    assert "live weights not found" in str(e.value)


def test_predict_checks_inputs_before_loading_models(monkeypatch, tmp_path):
    """A wrong path stops predict at once: no model is built and nothing is downloaded."""
    import huggingface_hub

    def must_not_download(*a, **k):
        raise AssertionError("predict downloaded weights before checking its inputs")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", must_not_download)
    for argv, expected in ((["--image_path", str(tmp_path / "missing.tif")], "image not found"),
                           (["--image_path", __file__, "--cropmodel", str(tmp_path / "x.ckpt")], "crop_weights not found")):
        monkeypatch.setattr(sys, "argv", ["treedetect", "predict", *argv])
        with pytest.raises(SystemExit) as e:
            main()
        assert expected in str(e.value)


def test_importing_the_package_changes_no_global_state():
    """Importing every module must not lift PIL's image-size limit or replace DeepForest's transforms."""
    code = (
        "import importlib, PIL.Image as I, deepforest.dataset as d\n"
        "limit, transform = I.MAX_IMAGE_PIXELS, d.get_transform\n"
        "for m in ['coordref','utils','pipeline','filters','marsh','treetrack','liveanddeadmodels','fcc','SAM',"
        "'cropmodel','runconfig','sites','weights','main','geometry']:\n"
        "    importlib.import_module('Treedetect.' + m)\n"
        "assert I.MAX_IMAGE_PIXELS == limit, I.MAX_IMAGE_PIXELS\n"
        "assert d.get_transform is transform\n"
        "print('clean')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False,
                       env={"PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin",
                            "MPLBACKEND": "Agg"})
    assert r.returncode == 0 and "clean" in r.stdout, r.stderr[-1500:]


def test_image_size_limit_is_restored(rgb_tile):
    from PIL import Image

    from Treedetect.coordref import get_size
    before = Image.MAX_IMAGE_PIXELS
    assert get_size(rgb_tile) == (100, 80)
    assert before == Image.MAX_IMAGE_PIXELS


def test_run_template_and_missing_config(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["treedetect", "run", "--template"])
    main()
    out = capsys.readouterr().out
    assert out.startswith("# Treedetect run configuration") and "[sites.pc]" in out
    monkeypatch.setattr(sys, "argv", ["treedetect", "run"])
    with pytest.raises(SystemExit) as e:
        main()
    assert "--template" in str(e.value)
