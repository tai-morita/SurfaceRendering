import numpy as np
import pytest

vtk = pytest.importorskip("vtk")

from surface_rendering.surface import build_discrete_volume, build_surface
from surface_rendering.volume import numpy_to_vtk_image


def test_threshold_surface_has_geometry() -> None:
    z, y, x = np.indices((24, 24, 24))
    volume = ((x - 12) ** 2 + (y - 12) ** 2 + (z - 12) ** 2).astype(np.float32)
    image = numpy_to_vtk_image(volume, (2.0, 0.5, 0.25))

    pipeline = build_surface(image, threshold=35.0)

    assert image.GetDimensions() == (24, 24, 24)
    assert image.GetSpacing() == (0.25, 0.5, 2.0)
    assert pipeline.contour.GetOutput().GetNumberOfPoints() > 0
    assert pipeline.contour.GetOutput().GetNumberOfCells() > 0


def test_two_surfaces_have_independent_opacity() -> None:
    z, y, x = np.indices((24, 24, 24))
    first = ((x - 8) ** 2 + (y - 8) ** 2 + (z - 8) ** 2).astype(np.float32)
    second = ((x - 16) ** 2 + (y - 16) ** 2 + (z - 16) ** 2).astype(np.float32)

    first_pipeline = build_surface(numpy_to_vtk_image(first), threshold=35.0)
    second_pipeline = build_surface(numpy_to_vtk_image(second), threshold=35.0)
    first_pipeline.actor.GetProperty().SetOpacity(0.25)
    second_pipeline.actor.GetProperty().SetOpacity(0.75)

    assert first_pipeline.actor is not second_pipeline.actor
    assert first_pipeline.actor.GetProperty().GetOpacity() == pytest.approx(0.25)
    assert second_pipeline.actor.GetProperty().GetOpacity() == pytest.approx(0.75)
    assert first_pipeline.contour.GetOutput().GetNumberOfCells() > 0
    assert second_pipeline.contour.GetOutput().GetNumberOfCells() > 0


def _color_at(pipeline, value: float) -> tuple[float, float, float]:
    color = [0.0, 0.0, 0.0]
    pipeline.color_transfer.GetColor(value, color)
    return tuple(color)


def test_discrete_volume_uses_one_color_per_integer_interval() -> None:
    volume = np.array([[[0.0, 0.9], [1.1, 1.9], [2.1, 2.9]]], dtype=np.float32)
    pipeline = build_discrete_volume(numpy_to_vtk_image(volume))

    assert (pipeline.minimum_bin, pipeline.maximum_bin) == (0, 3)
    assert _color_at(pipeline, 0.1) == pytest.approx(_color_at(pipeline, 0.9))
    assert _color_at(pipeline, 1.1) == pytest.approx(_color_at(pipeline, 1.9))
    assert _color_at(pipeline, 2.1) == pytest.approx(_color_at(pipeline, 2.9))
    assert _color_at(pipeline, 0.9) != pytest.approx(_color_at(pipeline, 1.1))
    assert _color_at(pipeline, 1.9) != pytest.approx(_color_at(pipeline, 2.1))


def test_discrete_volumes_have_independent_opacity() -> None:
    image = numpy_to_vtk_image(np.arange(8, dtype=np.float32).reshape(2, 2, 2))
    first_pipeline = build_discrete_volume(image, opacity=0.25)
    second_pipeline = build_discrete_volume(image, opacity=0.75)

    assert first_pipeline.volume is not second_pipeline.volume
    assert first_pipeline.opacity_transfer is not second_pipeline.opacity_transfer
    assert first_pipeline.opacity_transfer.GetValue(0.5) == pytest.approx(0.25)
    assert second_pipeline.opacity_transfer.GetValue(0.5) == pytest.approx(0.75)


def test_discrete_volume_hides_zero_valued_background() -> None:
    image = numpy_to_vtk_image(np.array([[[-1, 0, 1]]], dtype=np.float32))
    pipeline = build_discrete_volume(image, opacity=0.6)

    assert pipeline.opacity_transfer.GetValue(-0.5) == pytest.approx(0.6)
    assert pipeline.opacity_transfer.GetValue(0.0) == pytest.approx(0.0)
    assert pipeline.opacity_transfer.GetValue(0.5) == pytest.approx(0.6)
