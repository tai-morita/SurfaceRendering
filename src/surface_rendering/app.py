"""PySide6 desktop application for TIFF surface rendering."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera

from .io import VolumeData, load_volume
from .surface import (
    SurfacePipeline,
    VolumePipeline,
    build_discrete_volume,
    build_surface,
    set_discrete_volume_opacity,
)
from .volume import numpy_to_vtk_image


@dataclass
class VolumeSlot:
    """State for one of the two independently rendered volumes."""

    volume: VolumeData | None = None
    vtk_image: object | None = None
    pipeline: SurfacePipeline | VolumePipeline | None = None
    color_mode: bool = False


class DragPanInteractorStyle(vtkInteractorStyleTrackballCamera):
    """Use left drag for panning and middle drag for camera rotation."""

    def OnLeftButtonDown(self) -> None:
        vtkInteractorStyleTrackballCamera.OnMiddleButtonDown(self)

    def OnLeftButtonUp(self) -> None:
        vtkInteractorStyleTrackballCamera.OnMiddleButtonUp(self)

    def OnMiddleButtonDown(self) -> None:
        vtkInteractorStyleTrackballCamera.OnLeftButtonDown(self)

    def OnMiddleButtonUp(self) -> None:
        vtkInteractorStyleTrackballCamera.OnLeftButtonUp(self)


class MainWindow(QtWidgets.QMainWindow):
    """Main surface-rendering window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("3D TIFF Surface Renderer")
        self.resize(1280, 820)
        self.slots = [VolumeSlot(), VolumeSlot()]
        self._build_ui()
        self._configure_vtk()

    def _build_ui(self) -> None:
        self.open_buttons: list[QtWidgets.QPushButton] = []
        self.color_buttons: list[QtWidgets.QPushButton] = []
        self.thresholds: list[QtWidgets.QDoubleSpinBox] = []
        self.opacity_sliders: list[QtWidgets.QSlider] = []
        controls = QtWidgets.QHBoxLayout()
        for slot_index in range(2):
            panel = QtWidgets.QGroupBox(f"Volume {slot_index + 1}")
            panel_layout = QtWidgets.QVBoxLayout(panel)
            open_button = QtWidgets.QPushButton("Open TIFF")
            open_button.clicked.connect(
                lambda checked=False, index=slot_index: self.open_file(index)
            )
            threshold = QtWidgets.QDoubleSpinBox()
            threshold.setDecimals(4)
            threshold.setRange(0.0, 1.0)
            threshold.setSingleStep(1.0)
            threshold.valueChanged.connect(
                lambda value, index=slot_index: self.update_surface(index)
            )
            color_button = QtWidgets.QPushButton("Color")
            color_button.setCheckable(True)
            color_button.setToolTip("Render values in discrete [n, n + 1) color bins")
            color_button.toggled.connect(
                lambda enabled, index=slot_index: self.set_color_mode(index, enabled)
            )
            opacity = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            opacity.setRange(0, 100)
            opacity.setValue(100)
            opacity.valueChanged.connect(
                lambda value, index=slot_index: self.update_opacity(index, value)
            )
            panel_layout.addWidget(open_button)
            threshold_row = QtWidgets.QHBoxLayout()
            threshold_row.addWidget(QtWidgets.QLabel("Threshold"))
            threshold_row.addWidget(threshold)
            panel_layout.addLayout(threshold_row)
            panel_layout.addWidget(color_button)
            opacity_row = QtWidgets.QHBoxLayout()
            opacity_row.addWidget(QtWidgets.QLabel("Opacity"))
            opacity_row.addWidget(opacity)
            panel_layout.addLayout(opacity_row)
            controls.addWidget(panel)
            self.open_buttons.append(open_button)
            self.color_buttons.append(color_button)
            self.thresholds.append(threshold)
            self.opacity_sliders.append(opacity)

        reset_button = QtWidgets.QPushButton("Reset View")
        reset_button.clicked.connect(self.reset_view)
        controls.addWidget(reset_button)

        self.info = QtWidgets.QLabel("Open a multipage TIFF or OME-TIFF to begin.")
        self.info.setWordWrap(True)
        self.info.setMinimumWidth(280)

        self.vtk_widget = QVTKRenderWindowInteractor(self)
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        layout.addLayout(controls)
        layout.addWidget(self.vtk_widget, stretch=1)
        layout.addWidget(self.info)
        self.setCentralWidget(content)

    def _configure_vtk(self) -> None:
        self.renderer = self._new_renderer()
        render_window = self.vtk_widget.GetRenderWindow()
        render_window.AddRenderer(self.renderer)
        self.interactor = render_window.GetInteractor()
        self.interactor.SetInteractorStyle(DragPanInteractorStyle())
        self.interactor.Initialize()
        self.renderer.SetBackground(0.055, 0.07, 0.095)
        self._render()

    def _new_renderer(self):
        import vtk

        renderer = vtk.vtkRenderer()
        renderer.SetBackground(0.055, 0.07, 0.095)
        return renderer

    def open_file(self, slot_index: int) -> None:
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            f"Open 3D volume for Volume {slot_index + 1}",
            str(Path.home()),
            "Volume files (*.tif *.tiff *.npy);;TIFF files (*.tif *.tiff);;NumPy files (*.npy);;All files (*.*)",
        )
        if filename:
            self.load_file(slot_index, Path(filename))

    def load_file(self, slot_index: int, path: Path) -> None:
        try:
            volume = load_volume(path)
            vtk_image = numpy_to_vtk_image(volume.array, volume.spacing)
            minimum = float(volume.array.min())
            maximum = float(volume.array.max())
            slot = self.slots[slot_index]
            self._remove_pipeline(slot)
            slot.volume = volume
            slot.vtk_image = vtk_image
            threshold = self.thresholds[slot_index]
            threshold.blockSignals(True)
            threshold.setRange(minimum, maximum)
            threshold.setValue(minimum + (maximum - minimum) * 0.35)
            threshold.blockSignals(False)
            self.update_surface(slot_index)
            self._update_info()
        except Exception as error:
            QtWidgets.QMessageBox.critical(self, "Could not open volume", str(error))

    @QtCore.Slot()
    def update_surface(self, slot_index: int) -> None:
        slot = self.slots[slot_index]
        if slot.vtk_image is None:
            return
        self._remove_pipeline(slot)
        opacity = self.opacity_sliders[slot_index].value() / 100.0
        if slot.color_mode:
            new_pipeline = build_discrete_volume(slot.vtk_image, opacity)
            self.renderer.AddVolume(new_pipeline.volume)
        else:
            new_pipeline = build_surface(
                slot.vtk_image, self.thresholds[slot_index].value(),
                color=(0.96, 0.62, 0.18) if slot_index == 0 else (0.18, 0.68, 0.96),
            )
            new_pipeline.actor.GetProperty().SetOpacity(opacity)
            self.renderer.AddActor(new_pipeline.actor)
        slot.pipeline = new_pipeline
        self._render()
        self._update_info()

    def set_color_mode(self, slot_index: int, enabled: bool) -> None:
        slot = self.slots[slot_index]
        slot.color_mode = enabled
        self.thresholds[slot_index].setEnabled(not enabled)
        self.update_surface(slot_index)

    def update_opacity(self, slot_index: int, value: int) -> None:
        pipeline = self.slots[slot_index].pipeline
        if pipeline is None:
            return
        opacity = value / 100.0
        if isinstance(pipeline, SurfacePipeline):
            pipeline.actor.GetProperty().SetOpacity(opacity)
        else:
            set_discrete_volume_opacity(pipeline, opacity)
        self._render()
        self._update_info()

    def _remove_pipeline(self, slot: VolumeSlot) -> None:
        if slot.pipeline is not None:
            if isinstance(slot.pipeline, SurfacePipeline):
                self.renderer.RemoveActor(slot.pipeline.actor)
            else:
                self.renderer.RemoveVolume(slot.pipeline.volume)
            slot.pipeline = None

    def reset_view(self) -> None:
        self.renderer.ResetCamera()
        self._render()

    def _update_info(self) -> None:
        render_window = self.vtk_widget.GetRenderWindow()
        render_window.Render()
        lines = []
        for index, slot in enumerate(self.slots):
            if slot.volume is None:
                lines.append(f"Volume {index + 1}: empty")
                continue
            description = (
                f"Volume {index + 1}: {slot.volume.source.name} | "
                f"shape ZYX={slot.volume.shape} | dtype={slot.volume.array.dtype} | "
                f"spacing ZYX={slot.volume.spacing}"
            )
            if isinstance(slot.pipeline, SurfacePipeline):
                output = slot.pipeline.contour.GetOutput()
                description += (
                    f" | threshold surface: points={output.GetNumberOfPoints()}, "
                    f"cells={output.GetNumberOfCells()}"
                )
            elif isinstance(slot.pipeline, VolumePipeline):
                description += (
                    f" | discrete color bins=[{slot.pipeline.minimum_bin}, "
                    f"{slot.pipeline.maximum_bin})"
                )
            lines.append(
                f"{description} | opacity={self.opacity_sliders[index].value()}%"
            )
        lines.append(f"OpenGL={render_window.GetOpenGLSupport()}")
        self.info.setText("\n".join(lines))

    def _render(self) -> None:
        self.vtk_widget.GetRenderWindow().Render()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.vtk_widget.Finalize()
        event.accept()


def main() -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
