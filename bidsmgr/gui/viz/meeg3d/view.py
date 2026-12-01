"""The MEG/EEG 3-D view: the sensors as lit spheres coloured by a value,
the helmet as glass, the head shape, the landmarks and the head coils.

OpenGL 3.3 core through PyOpenGL, like the MRI renderer but sharing no code
with it (D13). A sphere is an instanced quad facing the camera, the sphere
worked out per pixel (its normal for the light, its depth for the depth
buffer), so spheres of any size intersect correctly; point sprites were not
used because the largest point a driver draws differs between systems. The
helmet is drawn last as glass: back faces, then front faces, blended,
without writing depth, brighter where it is seen edge on.

Picking, the camera and what is drawn are Qt-free in :mod:`bidsmgr.viz.meeg3d`;
this widget uploads, draws, paints the labels over the render and turns
gestures into camera moves. Created with its panel (a GL widget added to a
visible window makes Qt recreate the native window on Windows and Linux),
uploaded only when shown.
"""

from __future__ import annotations

import ctypes
import logging
from typing import Optional

import numpy as np
from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QSurfaceFormat
from PyQt6.QtWidgets import QToolTip
from PyQt6.QtOpenGLWidgets import QOpenGLWidget

from ....viz.meeg3d import Camera, Scene3D, pick, project
from ....viz.theme import parse_colour
from .. import fonts

log = logging.getLogger(__name__)
GL = None  # bound on first use

_SPHERE_VERT = """
#version 330 core
layout(location = 0) in vec2 corner;
layout(location = 1) in vec3 centre;
layout(location = 2) in vec4 colour;
layout(location = 3) in float radius;
uniform mat4 uView;
uniform mat4 uProj;
out vec2 vCorner;
out vec4 vColour;
out vec3 vCentre;
out float vRadius;
void main() {
    vec4 c = uView * vec4(centre, 1.0);
    vec3 p = c.xyz + vec3(corner * radius, 0.0);
    vCorner = corner;
    vColour = colour;
    vCentre = c.xyz;
    vRadius = radius;
    gl_Position = uProj * vec4(p, 1.0);
}
"""

_SPHERE_FRAG = """
#version 330 core
in vec2 vCorner;
in vec4 vColour;
in vec3 vCentre;
in float vRadius;
uniform mat4 uProj;
uniform vec3 uLight;
out vec4 frag;
void main() {
    float r2 = dot(vCorner, vCorner);
    if (r2 > 1.0) discard;
    vec3 n = vec3(vCorner, sqrt(1.0 - r2));
    vec3 l = normalize(uLight);
    float diffuse = max(dot(n, l), 0.0);
    float specular = pow(max(dot(reflect(-l, n), vec3(0.0, 0.0, 1.0)), 0.0), 32.0);
    vec3 rgb = vColour.rgb * (0.38 + 0.62 * diffuse) + 0.22 * specular;
    frag = vec4(rgb, vColour.a);
    vec4 surface = uProj * vec4(vCentre + n * vRadius, 1.0);
    gl_FragDepth = 0.5 * (surface.z / surface.w) + 0.5;
}
"""

_MESH_VERT = """
#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec4 colour;
uniform mat4 uView;
uniform mat4 uProj;
out vec3 vNormal;
out vec3 vView;
out vec4 vColour;
void main() {
    vec4 p = uView * vec4(position, 1.0);
    vNormal = mat3(uView) * normal;
    vView = p.xyz;
    vColour = colour;
    gl_Position = uProj * p;
}
"""

_MESH_FRAG = """
#version 330 core
in vec3 vNormal;
in vec3 vView;
in vec4 vColour;
uniform vec4 uColour;
uniform int uField;
out vec4 frag;
void main() {
    vec3 n = normalize(vNormal);
    vec3 v = normalize(-vView);
    float facing = abs(dot(n, v));
    float rim = pow(1.0 - facing, 2.5);
    if (uField == 1) {
        // The field painted on the glass, lit a little so the shape reads,
        // still brighter where the surface is seen edge on.
        vec3 rgb = vColour.rgb * (0.75 + 0.25 * facing);
        frag = vec4(rgb, vColour.a * (0.55 + 0.45 * rim));
    } else {
        frag = vec4(uColour.rgb, uColour.a * (0.35 + 0.65 * rim));
    }
}
"""

#: A quad's corners (two triangles as a strip).
_QUAD = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]], dtype=np.float32)


def surface_format() -> QSurfaceFormat:
    """OpenGL 3.3 core, depth, 4x multisampling: asked for by the widget
    itself. The app sets 3.3 core as the default before it starts, but a
    view made where that was not done (a test, a script) got the legacy
    context and its shaders did not compile ("#version" a syntax error)."""
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    return fmt


def _rgba(value: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    r, g, b, _a = parse_colour(value)
    return r / 255.0, g / 255.0, b / 255.0, float(alpha)


def mesh_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Per-vertex normals: the area-weighted mean of the faces' normals."""
    v = np.asarray(vertices, dtype=float)
    t = np.asarray(triangles, dtype=int)
    faces = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    normals = np.zeros_like(v)
    for k in range(3):
        np.add.at(normals, t[:, k], faces)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    length[length == 0] = 1.0
    return normals / length


class MeegView3D(QOpenGLWidget):
    """The 3-D view of one recording's sensors."""

    #: A sensor was clicked: its channel names.
    clicked = pyqtSignal(tuple)

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.setFormat(surface_format())
        self.ctx = ctx
        self.camera = Camera()
        self.scene: Optional[Scene3D] = None
        self.colours = np.zeros((0, 4), dtype=np.float32)
        self.bad: set[str] = set()
        self.focus: Optional[str] = None
        self.show_head = True
        #: Painted over the render last: ``overlay(painter, width, height)``
        #: (the panel's colour bar and caption).
        self.overlay = None
        #: Pixels kept free on the right for the overlay's colour bar: the
        #: render fits the rest.
        self.reserve_right = 0
        #: What a hovered sensor says: ``describe(name)`` (its value), else
        #: its name.
        self.describe = None
        #: Per surface vertex RGBA (0 to 1): the field painted on the glass;
        #: None draws plain glass.
        self.surface_colours: Optional[np.ndarray] = None
        #: The sensors' size as a share of their own (smaller, as dots, when
        #: the field is painted on the surface).
        self.sensor_scale = 1.0
        self.gl_ok = False
        self.gl_error = ""
        self._dirty = True
        self._press: Optional[QPointF] = None
        self._moved = False
        self.setMouseTracking(True)
        self.setMinimumSize(fonts.px(120), fonts.px(120))

    # -- content -------------------------------------------------------------

    def set_scene(self, scene: Optional[Scene3D]) -> None:
        if scene is not self.scene:
            self.scene = scene
            self._dirty = True
            self.update()

    def set_colours(self, colours) -> None:
        """One RGBA (0 to 1) per sensor of the scene."""
        self.colours = np.asarray(colours, dtype=np.float32).reshape(-1, 4)
        self._dirty = True
        self.update()

    def set_surface_colours(self, colours) -> None:
        self.surface_colours = None if colours is None else \
            np.asarray(colours, dtype=np.float32).reshape(-1, 4)
        self._dirty = True
        self.update()

    def view_preset(self, name: str) -> None:
        self.camera.preset(name)
        self.update()

    # -- GL ------------------------------------------------------------------

    def initializeGL(self) -> None:  # noqa: N802
        global GL
        try:
            from OpenGL import GL as _GL

            GL = _GL
            self._sphere_prog = self._program(_SPHERE_VERT, _SPHERE_FRAG)
            self._mesh_prog = self._program(_MESH_VERT, _MESH_FRAG)
            self._sphere_vao = GL.glGenVertexArrays(1)
            self._quad_vbo, self._inst_vbo = GL.glGenBuffers(2)
            GL.glBindVertexArray(self._sphere_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._quad_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, _QUAD.nbytes, _QUAD, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 8, None)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._inst_vbo)
            stride = 8 * 4                     # centre 3, colour 4, radius 1
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, None)
            GL.glVertexAttribDivisor(1, 1)
            GL.glEnableVertexAttribArray(2)
            GL.glVertexAttribPointer(2, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(12))
            GL.glVertexAttribDivisor(2, 1)
            GL.glEnableVertexAttribArray(3)
            GL.glVertexAttribPointer(3, 1, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(28))
            GL.glVertexAttribDivisor(3, 1)
            self._mesh_vao = GL.glGenVertexArrays(1)
            self._mesh_vbo, self._mesh_ebo = GL.glGenBuffers(2)
            GL.glBindVertexArray(0)
            self._instances = 0
            self._mesh_count = 0
            self._dirty = True
            self.gl_ok = True
        except Exception as exc:  # noqa: BLE001 - said, not fatal: the 2-D map stays
            self.gl_ok = False
            self.gl_error = str(exc)
            log.warning("MEG/EEG 3-D initialisation failed: %s", exc)

    def _program(self, vsrc: str, fsrc: str):
        def stage(src, kind):
            sh = GL.glCreateShader(kind)
            GL.glShaderSource(sh, src)
            GL.glCompileShader(sh)
            if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
                raise RuntimeError(GL.glGetShaderInfoLog(sh).decode())
            return sh

        vs, fs = stage(vsrc, GL.GL_VERTEX_SHADER), stage(fsrc, GL.GL_FRAGMENT_SHADER)
        prog = GL.glCreateProgram()
        GL.glAttachShader(prog, vs)
        GL.glAttachShader(prog, fs)
        GL.glLinkProgram(prog)
        if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
            raise RuntimeError(GL.glGetProgramInfoLog(prog).decode())
        GL.glDeleteShader(vs)
        GL.glDeleteShader(fs)
        return prog

    def _instances_data(self) -> np.ndarray:
        """Every sphere: the sensors (coloured), the head shape, the
        landmarks, the coils."""
        scene, theme = self.scene, self.ctx.theme
        rows = []
        n = len(scene.sensors.positions)
        colours = self.colours if len(self.colours) == n else \
            np.tile(np.array(_rgba(theme.plot_foreground, 0.9), np.float32), (n, 1))
        bad = _rgba(theme.token("error", "#f85149"))
        for k, (p, name) in enumerate(zip(scene.sensors.positions,
                                          scene.sensors.names or [""] * n)):
            c = bad if any(part in self.bad for part in name.split("/")) else colours[k]
            rows.append([*p, *c, scene.sensors.radius * self.sensor_scale])
        if self.show_head:
            dim = _rgba(theme.dim, 1.0)
            rows += [[*p, *dim, scene.head_points.radius] for p in scene.head_points.positions]
            accent = _rgba(theme.accent)
            rows += [[*p, *accent, scene.landmarks.radius] for p in scene.landmarks.positions]
            coil = _rgba(theme.token("warning", "#d29922"))
            rows += [[*p, *coil, scene.coils.radius] for p in scene.coils.positions]
        return np.asarray(rows, dtype=np.float32).reshape(-1, 8)

    def _upload(self) -> None:
        data = self._instances_data()
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._inst_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data if data.size else None,
                        GL.GL_DYNAMIC_DRAW)
        self._instances = int(data.shape[0])
        scene = self.scene
        self._mesh_count = 0
        if scene.surface_vertices is not None and scene.surface_triangles is not None \
                and len(scene.surface_triangles):
            v = np.asarray(scene.surface_vertices, dtype=np.float32)
            nrm = mesh_normals(v, scene.surface_triangles).astype(np.float32)
            colours = self.surface_colours
            if colours is None or len(colours) != len(v):
                colours = np.zeros((len(v), 4), dtype=np.float32)
            self._field_on = self.surface_colours is not None and \
                len(self.surface_colours) == len(v)
            inter = np.ascontiguousarray(np.hstack([v, nrm, colours]), dtype=np.float32)
            tri = np.ascontiguousarray(scene.surface_triangles, dtype=np.uint32)
            GL.glBindVertexArray(self._mesh_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._mesh_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, inter.nbytes, inter, GL.GL_STATIC_DRAW)
            stride = 10 * 4                     # position 3, normal 3, colour 4
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, None)
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(12))
            GL.glEnableVertexAttribArray(2)
            GL.glVertexAttribPointer(2, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(24))
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._mesh_ebo)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, tri.nbytes, tri, GL.GL_STATIC_DRAW)
            GL.glBindVertexArray(0)
            self._mesh_count = int(tri.size)
        self._dirty = False

    def render_width(self) -> int:
        return max(1, self.width() - int(self.reserve_right))

    def matrices(self) -> tuple[np.ndarray, np.ndarray]:
        aspect = self.render_width() / max(self.height(), 1)
        return self.camera.matrices(self.scene, aspect)

    def paintGL(self) -> None:  # noqa: N802
        theme = self.ctx.theme
        bg = _rgba(theme.plot_background)
        dpr = self.devicePixelRatioF()
        if not self.gl_ok:
            return
        GL.glViewport(0, 0, int(self.width() * dpr), int(self.height() * dpr))
        GL.glClearColor(bg[0], bg[1], bg[2], 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glViewport(0, 0, int(self.render_width() * dpr), int(self.height() * dpr))
        if self.scene is None or not len(self.scene.sensors.positions):
            return
        if self._dirty:
            self._upload()
        view, proj = self.matrices()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
        GL.glUseProgram(self._sphere_prog)
        u = lambda n: GL.glGetUniformLocation(self._sphere_prog, n)  # noqa: E731
        GL.glUniformMatrix4fv(u("uView"), 1, GL.GL_TRUE, view.astype(np.float32))
        GL.glUniformMatrix4fv(u("uProj"), 1, GL.GL_TRUE, proj.astype(np.float32))
        GL.glUniform3f(u("uLight"), 0.35, 0.55, 1.0)
        GL.glBindVertexArray(self._sphere_vao)
        GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, self._instances)
        if self._mesh_count:
            GL.glUseProgram(self._mesh_prog)
            m = lambda n: GL.glGetUniformLocation(self._mesh_prog, n)  # noqa: E731
            GL.glUniformMatrix4fv(m("uView"), 1, GL.GL_TRUE, view.astype(np.float32))
            GL.glUniformMatrix4fv(m("uProj"), 1, GL.GL_TRUE, proj.astype(np.float32))
            glass = _rgba(theme.plot_foreground, 0.28 if theme.dark else 0.22)
            GL.glUniform4f(m("uColour"), *glass)
            GL.glUniform1i(m("uField"), 1 if getattr(self, "_field_on", False) else 0)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            GL.glEnable(GL.GL_CULL_FACE)
            GL.glBindVertexArray(self._mesh_vao)
            for face in (GL.GL_FRONT, GL.GL_BACK):      # the far side first
                GL.glCullFace(face)
                GL.glDrawElements(GL.GL_TRIANGLES, self._mesh_count, GL.GL_UNSIGNED_INT, None)
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        self._paint_labels(view, proj)

    def _paint_labels(self, view, proj) -> None:
        """The landmarks' names and the outlined sensor, painted over the
        render (a QPainter on the GL widget after the GL calls)."""
        scene, theme = self.scene, self.ctx.theme
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(fonts.font(fonts.SMALL_PX, bold=True))
        w, h = self.render_width(), self.height()
        if self.show_head and len(scene.landmarks.positions):
            px, _d = project(scene.landmarks.positions, view, proj, w, h)
            p.setPen(QColor(*parse_colour(theme.accent)))
            for (x, y), name in zip(px, scene.landmarks.names):
                p.drawText(QPointF(float(x) + fonts.px(6), float(y) - fonts.px(4)), name)
        if scene.frame == "head":
            # The head frame's origin and axes, 3 cm each: R(ight),
            # A(nterior), S(uperior), as the coordinate system names them.
            ends = np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.03, 0.0],
                             [0.0, 0.0, 0.03]])
            at, _d = project(ends, view, proj, w, h)
            o = QPointF(float(at[0, 0]), float(at[0, 1]))
            for k, (letter, token) in enumerate((("R", "error"), ("A", "success"),
                                                 ("S", "accent")), start=1):
                colour = QColor(*parse_colour(theme.accent if token == "accent"
                                              else theme.token(token, theme.accent)))
                pen = QPen(colour)
                pen.setWidthF(2.0)
                p.setPen(pen)
                tip = QPointF(float(at[k, 0]), float(at[k, 1]))
                p.drawLine(o, tip)
                p.drawText(tip + QPointF(fonts.px(3), -fonts.px(3)), letter)
        if self.focus is not None and len(scene.sensors.positions):
            names = list(scene.sensors.names)
            k = next((i for i, n in enumerate(names) if self.focus in n.split("/")), None)
            if k is not None:
                where, _d = project(scene.sensors.positions[k:k + 1], view, proj, w, h)
                pen = QPen(QColor(*parse_colour(theme.accent)))
                pen.setWidthF(2.0)
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(float(where[0, 0]), float(where[0, 1])),
                              fonts.px(9), fonts.px(9))
        if self.overlay is not None:
            self.overlay(p, self.width(), h)
        p.end()

    # -- gestures --------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = event.position()
            self._moved = False

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._press is None or not (event.buttons() & Qt.MouseButton.LeftButton):
            k = self.sensor_at(event.position().x(), event.position().y())
            if k is None:
                QToolTip.hideText()
            else:
                name = self.scene.sensors.names[k]
                text = self.describe(name) if self.describe is not None else name
                QToolTip.showText(event.globalPosition().toPoint(), text, self)
            return
        pos = event.position()
        dx, dy = pos.x() - self._press.x(), pos.y() - self._press.y()
        if abs(dx) + abs(dy) > 2:
            self._moved = True
        self.camera.orbit(-dx * 0.5, dy * 0.5)
        self._press = pos
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._press is not None \
                and not self._moved and self.scene is not None:
            k = self.sensor_at(event.position().x(), event.position().y())
            if k is not None:
                self.clicked.emit(tuple(self.scene.sensors.names[k].split("/")))
        self._press = None

    def sensor_at(self, x: float, y: float) -> Optional[int]:
        if self.scene is None:
            return None
        view, proj = self.matrices()
        return pick(self.scene.sensors.positions, view, proj, self.render_width(),
                    self.height(), x, y, fonts.px(10))

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = event.angleDelta().y() / 120.0
        self.camera.zoom_by(1.15 ** steps)
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.camera = Camera()
        self.update()


__all__ = ["MeegView3D", "mesh_normals"]
