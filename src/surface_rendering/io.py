"""TIFF, OME-TIFF, and NumPy volume loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile


@dataclass(frozen=True)
class VolumeData:
    """A 3D volume normalized to z, y, x order."""

    array: np.ndarray
    spacing: tuple[float, float, float]
    axes: str
    source: Path

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(value) for value in self.array.shape)


class VolumeLoadError(ValueError):
    """Raised when an input file cannot be interpreted as one 3D volume."""


def load_volume(path: str | Path) -> VolumeData:
    """Load a supported volume file as a contiguous z, y, x array."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".npy":
        return load_npy_volume(source)
    if suffix in {".tif", ".tiff"}:
        return load_tiff_volume(source)
    raise VolumeLoadError(f"Unsupported volume file extension: {source.suffix}")


def load_npy_volume(path: str | Path) -> VolumeData:
    """Load a 3D NumPy .npy array in z, y, x order."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        array = np.asarray(np.load(source, allow_pickle=False))
    except (ValueError, TypeError) as error:
        raise VolumeLoadError(f"Could not read NumPy volume: {source}") from error
    if array.ndim != 3:
        raise VolumeLoadError(
            f"Expected one 3D ZYX volume, got shape={array.shape}, axes=ZYX"
        )
    if not np.issubdtype(array.dtype, np.number):
        raise VolumeLoadError(f"Expected a numeric NumPy array, got dtype={array.dtype}")
    if not np.isfinite(array).all():
        raise VolumeLoadError("The NumPy volume contains NaN or infinite values")
    return VolumeData(
        array=np.ascontiguousarray(array),
        spacing=(1.0, 1.0, 1.0),
        axes="ZYX",
        source=source,
    )


def load_tiff_volume(path: str | Path) -> VolumeData:
    """Load a multipage TIFF or single-series OME-TIFF as z, y, x."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    with tifffile.TiffFile(source) as tif:
        series = _select_series(tif.series)
        array = np.asarray(series.asarray())
        axes = _normalize_axes(series.axes, array.ndim)
        spacing_by_axis = _read_spacing(series)

    if array.ndim != 3 or set(axes) != set("ZYX"):
        raise VolumeLoadError(
            f"Expected one 3D ZYX volume, got shape={array.shape}, axes={axes}"
        )

    order = tuple(axes.index(axis) for axis in "ZYX")
    normalized = np.transpose(array, order) if order != (0, 1, 2) else array
    spacing = tuple(float(spacing_by_axis.get(axis, 1.0)) for axis in "ZYX")
    return VolumeData(
        array=np.ascontiguousarray(normalized),
        spacing=spacing,
        axes="ZYX",
        source=source,
    )


def _select_series(series: list[Any]) -> Any:
    if not series:
        raise VolumeLoadError("The TIFF does not contain an image series")
    if len(series) > 1:
        three_dimensional = [item for item in series if item.ndim == 3]
        if len(three_dimensional) != 1:
            raise VolumeLoadError(
                f"Expected one 3D series, found {len(series)} series"
            )
        return three_dimensional[0]
    return series[0]


def _normalize_axes(axes: str | None, ndim: int) -> str:
    if not axes:
        if ndim == 3:
            return "ZYX"
        raise VolumeLoadError(f"Cannot infer axes for {ndim} dimensions")
    normalized = axes.upper()
    if normalized.startswith("Q") and len(normalized) == 3:
        normalized = "Z" + normalized[1:]
    if len(normalized) != ndim or any(axis not in "TCZYX" for axis in normalized):
        raise VolumeLoadError(f"Unsupported TIFF axes: {axes}")
    if any(axis in normalized for axis in "TC"):
        raise VolumeLoadError(f"Time/channel axes are not supported: {axes}")
    if set(normalized) != set("ZYX"):
        raise VolumeLoadError(f"Expected one 3D ZYX volume, got axes={axes}")
    return normalized


def _read_spacing(series: Any) -> dict[str, float]:
    spacing: dict[str, float] = {"Z": 1.0, "Y": 1.0, "X": 1.0}
    metadata = getattr(series, "metadata", None)
    if isinstance(metadata, dict):
        pixels = metadata.get("Pixels", metadata)
        mapping = {
            "PhysicalSizeZ": "Z",
            "PhysicalSizeY": "Y",
            "PhysicalSizeX": "X",
        }
        for key, axis in mapping.items():
            value = pixels.get(key)
            if value is not None:
                try:
                    spacing[axis] = float(value)
                except (TypeError, ValueError):
                    pass
    return spacing
