from pathlib import Path

import numpy as np
import tifffile

from surface_rendering.io import (
    VolumeLoadError,
    load_npy_volume,
    load_tiff_volume,
    load_volume,
)


def test_load_multipage_tiff_as_zyx(tmp_path: Path) -> None:
    expected = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5)
    path = tmp_path / "volume.tiff"
    tifffile.imwrite(path, expected, photometric="minisblack")

    volume = load_tiff_volume(path)

    np.testing.assert_array_equal(volume.array, expected)
    assert volume.axes == "ZYX"
    assert volume.shape == (3, 4, 5)
    assert volume.spacing == (1.0, 1.0, 1.0)


def test_load_raises_for_2d_tiff(tmp_path: Path) -> None:
    path = tmp_path / "image.tiff"
    tifffile.imwrite(path, np.zeros((4, 5), dtype=np.uint8))

    try:
        load_tiff_volume(path)
    except VolumeLoadError as error:
        assert "3D" in str(error)
    else:
        raise AssertionError("2D TIFF should be rejected")


def test_load_npy_volume_as_zyx(tmp_path: Path) -> None:
    expected = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    path = tmp_path / "volume.npy"
    np.save(path, expected)

    volume = load_volume(path)

    np.testing.assert_array_equal(volume.array, expected)
    assert volume.axes == "ZYX"
    assert volume.shape == (2, 3, 4)
    assert volume.spacing == (1.0, 1.0, 1.0)
    assert load_npy_volume(path).source == path


def test_load_raises_for_2d_npy(tmp_path: Path) -> None:
    path = tmp_path / "image.npy"
    np.save(path, np.zeros((4, 5), dtype=np.uint8))

    try:
        load_volume(path)
    except VolumeLoadError as error:
        assert "3D" in str(error)
    else:
        raise AssertionError("2D NumPy array should be rejected")
