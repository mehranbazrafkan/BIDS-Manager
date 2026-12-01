"""The MEG/EEG 3-D view: its own OpenGL widget, separate from the MRI
renderer (decision D13 of the qMRI/MEG plan), so no change made here can
regress the MRI 3-D view. It reads the app-wide surface format and the GPU
probe of ``canvases/render.py`` and changes nothing there."""

from .view import MeegView3D

__all__ = ["MeegView3D"]
