"""Surface extraction and VTK rendering objects."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor, inf, nextafter

import vtk


@dataclass
class SurfacePipeline:
    """VTK objects that make up one threshold surface."""

    contour: vtk.vtkFlyingEdges3D
    mapper: vtk.vtkPolyDataMapper
    actor: vtk.vtkActor


@dataclass
class VolumePipeline:
    """VTK objects that render one image with discrete scalar colors."""

    mapper: vtk.vtkGPUVolumeRayCastMapper
    color_transfer: vtk.vtkDiscretizableColorTransferFunction
    opacity_transfer: vtk.vtkPiecewiseFunction
    volume: vtk.vtkVolume
    minimum_bin: int
    maximum_bin: int


def build_surface(
    image: vtk.vtkImageData,
    threshold: float,
    color: tuple[float, float, float] = (0.96, 0.62, 0.18),
) -> SurfacePipeline:
    """Build a smoothed threshold surface from vtkImageData."""
    contour = vtk.vtkFlyingEdges3D()
    contour.SetInputData(image)
    contour.SetValue(0, float(threshold))
    contour.ComputeNormalsOn()
    contour.Update()

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(contour.GetOutputPort())
    normals.ConsistencyOn()
    normals.SplittingOff()
    normals.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    mapper.ScalarVisibilityOff()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetInterpolationToPhong()
    return SurfacePipeline(contour=contour, mapper=mapper, actor=actor)


def build_discrete_volume(
    image: vtk.vtkImageData, opacity: float = 1.0
) -> VolumePipeline:
    """Build a volume that assigns one palette color to each [n, n + 1) bin."""
    minimum, maximum = image.GetScalarRange()
    minimum_bin = floor(minimum)
    maximum_bin = floor(maximum) + 1
    number_of_bins = maximum_bin - minimum_bin

    palette = vtk.vtkColorSeries()
    palette.SetColorScheme(vtk.vtkColorSeries.BREWER_QUALITATIVE_SET3)
    color_transfer = vtk.vtkDiscretizableColorTransferFunction()
    color_transfer.SetRange(minimum_bin, maximum_bin)
    for bin_index in range(number_of_bins):
        color = palette.GetColor(bin_index % palette.GetNumberOfColors())
        color_transfer.AddRGBPoint(
            minimum_bin + bin_index,
            color.GetRed() / 255.0,
            color.GetGreen() / 255.0,
            color.GetBlue() / 255.0,
            1.0,
            1.0,
        )

    opacity_transfer = vtk.vtkPiecewiseFunction()

    mapper = vtk.vtkGPUVolumeRayCastMapper()
    mapper.SetInputData(image)

    property_ = vtk.vtkVolumeProperty()
    property_.SetColor(color_transfer)
    property_.SetScalarOpacity(opacity_transfer)
    property_.SetInterpolationTypeToNearest()
    property_.ShadeOn()

    volume = vtk.vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(property_)
    pipeline = VolumePipeline(
        mapper=mapper,
        color_transfer=color_transfer,
        opacity_transfer=opacity_transfer,
        volume=volume,
        minimum_bin=minimum_bin,
        maximum_bin=maximum_bin,
    )
    set_discrete_volume_opacity(pipeline, opacity)
    return pipeline


def set_discrete_volume_opacity(pipeline: VolumePipeline, opacity: float) -> None:
    """Set color-mode opacity while keeping zero-valued background transparent."""
    opacity_transfer = pipeline.opacity_transfer
    opacity_transfer.RemoveAllPoints()
    if pipeline.minimum_bin <= 0 < pipeline.maximum_bin:
        if pipeline.minimum_bin < 0:
            opacity_transfer.AddPoint(pipeline.minimum_bin, opacity)
            opacity_transfer.AddPoint(nextafter(0.0, -inf), opacity)
        opacity_transfer.AddPoint(0.0, 0.0)
        opacity_transfer.AddPoint(nextafter(0.0, inf), opacity)
        opacity_transfer.AddPoint(pipeline.maximum_bin, opacity)
    else:
        opacity_transfer.AddPoint(pipeline.minimum_bin, opacity)
        opacity_transfer.AddPoint(pipeline.maximum_bin, opacity)
    opacity_transfer.Modified()
    pipeline.volume.GetProperty().Modified()
