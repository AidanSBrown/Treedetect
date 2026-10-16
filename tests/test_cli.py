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
    for cmd in ("predict", "train", "sam", "track", "evaluate"):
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


def test_track_unknown_site(yearly_site, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["treedetect", "track", "--base_dir", str(tmp_path), "--site", "zz"])
    main()
    assert "not found" in capsys.readouterr().out


def test_module_entry_point():
    r = subprocess.run([sys.executable, "-m", "Treedetect.main", "-h"], capture_output=True, text=True, check=False,
                       env={"PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0 and "predict" in r.stdout
