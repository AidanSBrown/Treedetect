"""Stage 1 — raster preprocessing: 50 m patch size from the GSD, patch splitting, alpha-band removal."""

import numpy as np
from conftest import make_raster
from PIL import Image

from Treedetect.utils import alphabandconvert, patch_size_from_raster, split_raster_into_patches


def test_patch_size_is_50m_over_gsd(rgb_tile, tmp_path):
    assert patch_size_from_raster(rgb_tile) == 100  # 50 m / 0.5 m
    coarse = make_raster(tmp_path / "coarse.tif", np.zeros((3, 10, 10), np.uint8), res=3.0)
    assert patch_size_from_raster(coarse) == 17  # ceil(50 / 3)


def test_split_raster_writes_patches_and_skips_empty(rgb_tile, tmp_path):
    out = tmp_path / "patches"
    out.mkdir()
    split_raster_into_patches(rgb_tile, str(out), real_world_patch_size_m=25)  # 50 px patches on a 100x80 tile
    names = sorted(p.name for p in out.iterdir())
    # columns 0 and 50 x rows 0 and 50; the two all-zero patches at col 0 are skipped as empty
    assert names == ["tile_patch_0_50.png", "tile_patch_50_50.png"]
    with Image.open(out / "tile_patch_0_50.png") as im:
        assert im.size == (50, 50)


def test_alphabandconvert_drops_alpha_and_keeps_rgb_order(tmp_path):
    rgba = np.zeros((8, 8, 4), np.uint8)
    rgba[..., :3] = (10, 20, 30)
    rgba[..., 3] = 255
    p = tmp_path / "rgba.png"
    Image.fromarray(rgba).save(p)                      # an H x W x 4 uint8 array is read as RGBA
    arr = alphabandconvert(str(p))
    assert arr.shape == (8, 8, 3)
    assert arr[0, 0].tolist() == [10, 20, 30]  # RGB, not BGR: the crop classifier must receive this order
