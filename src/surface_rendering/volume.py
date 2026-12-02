"""Conversion from NumPy volumes to VTK image data."""

from __future__ import annotations

import numpy as np
import vtk
from vtk.util import numpy_support


def validate_volume(array: np.ndarray) -> np.ndarray:
    """Return a contiguous numeric 3D array suitable for VTK."""
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D array, got {array.ndim} dimensions")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"Expected a numeric array, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError("The volume contains NaN or infinite values")
    return np.ascontiguousarray(array)


def numpy_to_vtk_image(
    array: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> vtk.vtkImageData:
    """Convert a z, y, x NumPy array to vtkImageData."""
    volume = validate_volume(array)
    if len(spacing) != 3 or any(value <= 0 for value in spacing):
        raise ValueError(f"Spacing must contain three positive values: {spacing}")

    image = vtk.vtkImageData()
    depth, height, width = (int(value) for value in volume.shape)
    image.SetDimensions(width, height, depth)
    image.SetSpacing(*[float(value) for value in reversed(spacing)])
    vtk_array = numpy_support.numpy_to_vtk(
        volume.ravel(order="C"), deep=True, array_type=_vtk_scalar_type(volume)
    )
    image.GetPointData().SetScalars(vtk_array)
    return image


def _vtk_scalar_type(array: np.ndarray) -> int:
    return numpy_support.get_vtk_array_type(array.dtype)
