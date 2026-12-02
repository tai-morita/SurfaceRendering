# 3D TIFF Surface Renderer

Windows desktop application for viewing an intensity threshold surface or a discrete-color volume from a 3D TIFF, OME-TIFF, or NumPy `.npy` volume.

## Requirements

- Windows 10 or newer
- Python 3.10 or newer
- NVIDIA driver with OpenGL support (recommended for GPU-accelerated display)

VTK uses the system OpenGL implementation for surface rendering. This application does not require the CUDA toolkit for the initial workflow. CUDA can be added later for volume preprocessing when needed.

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run

```powershell
surface-renderer
```

or:

```powershell
python -m surface_rendering
```

## Build Windows executable

Install the build dependencies into the project virtual environment, then run
the PyInstaller spec file:

```powershell
python -m pip install -e ".[build]"
python -m PyInstaller --clean --noconfirm surface-renderer.spec
```

The executable is created at `dist\SurfaceRenderer.exe`. It is a GUI application,
so starting it does not open a console window. The build includes the PySide6 and
VTK runtime files and can be copied to another compatible Windows machine.

Open up to two multipage `.tif`, `.tiff`, or 3D `.npy` files using the `Volume 1` and `Volume 2` panels. TIFF and NumPy arrays are interpreted in Z/Y/X order. Each volume has its own threshold control. Use each `Opacity` slider to compare overlapping surfaces; opacity changes update the display without rebuilding the surface. In the VTK view, use left-button drag to pan, middle-button drag to rotate, and right-button drag or the mouse wheel to zoom. Use `Reset View` to restore the camera.

Enable a volume panel's `Color` button to switch it from the threshold surface to discrete volume rendering. The application automatically assigns one categorical palette color to every scalar interval $[n, n+1)$, so values in the same integer interval have the same color. Zero-valued background voxels are transparent in this mode. `Threshold` is disabled while Color is enabled because the entire scalar range is rendered. `Opacity` remains available and controls the transparency of nonzero values in that color volume. Disable `Color` to return to the threshold-surface view.

## Supported input

- Up to two independent 3D multipage TIFF or 3D OME-TIFF files
- Up to two independent 3D NumPy `.npy` files
- Numeric voxel types supported by NumPy and VTK
- OME physical sizes are used when available; missing spacing defaults to 1.0
- NumPy `.npy` files use spacing `(1.0, 1.0, 1.0)`
- Time and channel axes are rejected in this initial version

## Test

```powershell
python -m pytest
```

The GUI reports the loaded shape, dtype, spacing, surface geometry size, and OpenGL support status. To verify that NVIDIA is selected, inspect the renderer/vendor in the VTK diagnostics or the NVIDIA GPU activity view. Remote Desktop sessions can expose a different OpenGL renderer.

## Current limitations

- Surface extraction is threshold-based; discrete color mode is volume-rendered
- A maximum of two volumes can be displayed at once
- Folder-based slice stacks, label/mask workflows, and multiple OME series selection are not included yet
- Very large volumes may need downsampling or background processing before interactive use
