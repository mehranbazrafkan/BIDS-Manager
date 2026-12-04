"""What a widget shows, as an image, its OpenGL views included.

``QWidget.grab()`` of a widget holding a ``QOpenGLWidget`` redirects the GL
widget's painting, so its image, the labels painted over it and the legends
come out missing or under it (CROSS_PLATFORM_RULES 5.9). What the screen shows
is the framebuffer: :func:`grab_composed` lays each visible GL view's
``grabFramebuffer()`` at its place over the grab, then draws again the plain
widgets raised over a GL view (a busy note, a drop preview: 5.11).
"""

from __future__ import annotations

from PyQt6.QtCore import QPoint
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtWidgets import QWidget


def grab_composed(widget: QWidget) -> QImage:
    """``widget`` as it is on screen, every visible GL view in it composed."""
    from PyQt6.QtOpenGLWidgets import QOpenGLWidget

    image = widget.grab().toImage()
    views = [widget] if isinstance(widget, QOpenGLWidget) else [
        w for w in widget.findChildren(QOpenGLWidget) if w.isVisible()]
    if not views:
        return image
    dpr = image.devicePixelRatio()
    painter = QPainter(image)
    for view in views:
        frame = view.grabFramebuffer()
        frame.setDevicePixelRatio(dpr)
        at = QPoint(0, 0) if view is widget else view.mapTo(widget, QPoint(0, 0))
        painter.drawImage(at, frame)
        parent = view.parentWidget()
        if parent is None or view is widget:
            continue
        # Siblings raised over the view (later in the stacking order).
        siblings = [c for c in parent.children() if isinstance(c, QWidget)]
        for other in siblings[siblings.index(view) + 1:]:
            if (other.isVisible() and not isinstance(other, QOpenGLWidget)
                    and other.geometry().intersects(view.geometry())
                    and (widget is parent or widget.isAncestorOf(other))):
                painter.drawPixmap(other.mapTo(widget, QPoint(0, 0)), other.grab())
    painter.end()
    return image


__all__ = ["grab_composed"]
