"""The MEG/EEG 3-D view: the MEG coils as tiles and the EEG electrodes as
lit spheres, coloured by a value; the helmet as glass (or solid); the head
fitted to the digitised points; the head points, fiducials and head coils;
the orientation cube in the corner.

OpenGL 3.3 core through PyOpenGL, like the MRI renderer but sharing no
drawing code with it (D13), only the orientation cube's geometry and letters
(``render3d.cube_geometry``, ``make_cube_atlas``), so both 3-D views show
the same cube. A sphere is an instanced quad facing the camera, the sphere
worked out per pixel; a tile is an instanced box. Depth reads in three ways,
because a transparent helmet turned on screen flips in depth for the eye
(the Necker illusion): what is far fades towards the background, the far
side of the glass is dimmer than the near side, and the head is solid, so it
hides what is behind it. "No transparency" draws the helmet solid too.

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
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QSurfaceFormat
from PyQt6.QtWidgets import QToolTip
from PyQt6.QtOpenGLWidgets import QOpenGLWidget

from ....viz.meeg3d import Camera, Mesh, Scene3D, pick_item, pick_surface, project
from ....viz.theme import parse_colour
from .. import fonts

log = logging.getLogger(__name__)
GL = None  # bound on first use

#: Shared by every program: the colour fades towards the background with
#: depth (``uFog``: view distances where fading starts and is complete,
#: ``uFogColour``, ``uFogAmount`` at the far end).
_FOG = """
uniform vec2 uFog;
uniform vec3 uFogColour;
uniform float uFogAmount;
vec3 fogged(vec3 rgb, float depth) {
    float t = clamp((depth - uFog.x) / max(uFog.y - uFog.x, 1e-6), 0.0, 1.0);
    return mix(rgb, uFogColour, uFogAmount * t);
}
"""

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
""" + _FOG + """
void main() {
    float r2 = dot(vCorner, vCorner);
    if (r2 > 1.0) discard;
    vec3 n = vec3(vCorner, sqrt(1.0 - r2));
    vec3 l = normalize(uLight);
    float diffuse = max(dot(n, l), 0.0);
    float specular = pow(max(dot(reflect(-l, n), vec3(0.0, 0.0, 1.0)), 0.0), 32.0);
    vec3 rgb = vColour.rgb * (0.38 + 0.62 * diffuse) + 0.22 * specular;
    vec3 at = vCentre + n * vRadius;
    frag = vec4(fogged(rgb, -at.z), vColour.a);
    vec4 surface = uProj * vec4(at, 1.0);
    gl_FragDepth = 0.5 * (surface.z / surface.w) + 0.5;
}
"""

_TILE_VERT = """
#version 330 core
layout(location = 0) in vec3 corner;
layout(location = 1) in vec3 face;
layout(location = 2) in vec3 centre;
layout(location = 3) in vec3 axisU;
layout(location = 4) in vec3 axisV;
layout(location = 5) in vec3 axisW;
layout(location = 6) in vec4 colour;
uniform mat4 uView;
uniform mat4 uProj;
out vec3 vNormal;
out vec3 vView;
out vec4 vColour;
void main() {
    vec3 p = centre + corner.x * axisU + corner.y * axisV + corner.z * axisW;
    vec3 n = face.x * normalize(axisU) + face.y * normalize(axisV)
             + face.z * normalize(axisW);
    vec4 q = uView * vec4(p, 1.0);
    vNormal = mat3(uView) * n;
    vView = q.xyz;
    vColour = colour;
    gl_Position = uProj * q;
}
"""

_TILE_FRAG = """
#version 330 core
in vec3 vNormal;
in vec3 vView;
in vec4 vColour;
uniform vec3 uLight;
out vec4 frag;
""" + _FOG + """
void main() {
    vec3 n = normalize(vNormal);
    vec3 l = normalize(uLight);
    vec3 v = normalize(-vView);
    float diffuse = max(dot(n, l), 0.0);
    float specular = pow(max(dot(reflect(-l, n), v), 0.0), 24.0);
    vec3 rgb = vColour.rgb * (0.40 + 0.60 * diffuse) + 0.16 * specular;
    frag = vec4(fogged(rgb, -vView.z), vColour.a);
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

#: ``uMode``: 0 glass, 1 the field painted on glass, 2 solid (lit; with
#: ``uVertexColour`` the field's colours, else ``uColour``). ``uFar``: this
#: pass draws the far side (dimmer, a depth cue).
_MESH_FRAG = """
#version 330 core
in vec3 vNormal;
in vec3 vView;
in vec4 vColour;
uniform vec4 uColour;
uniform int uMode;
uniform int uVertexColour;
uniform int uFar;
uniform vec3 uLight;
out vec4 frag;
""" + _FOG + """
void main() {
    vec3 n = normalize(vNormal);
    vec3 v = normalize(-vView);
    if (dot(n, v) < 0.0) n = -n;       // lit from whichever side is seen
    float facing = abs(dot(n, v));
    float rim = pow(1.0 - facing, 2.5);
    float far = uFar == 1 ? 0.45 : 1.0;
    if (uMode == 2) {
        vec3 base = uVertexColour == 1 ? vColour.rgb : uColour.rgb;
        vec3 l = normalize(uLight);
        float diffuse = max(dot(n, l), 0.0);
        float specular = pow(max(dot(reflect(-l, n), v), 0.0), 20.0);
        vec3 rgb = base * (0.42 + 0.58 * diffuse) + 0.10 * specular;
        frag = vec4(fogged(rgb, -vView.z), uColour.a);
    } else if (uMode == 1) {
        vec3 rgb = vColour.rgb * (0.75 + 0.25 * facing);
        frag = vec4(fogged(rgb, -vView.z), vColour.a * (0.55 + 0.45 * rim) * far);
    } else {
        frag = vec4(fogged(uColour.rgb, -vView.z), uColour.a * (0.35 + 0.65 * rim) * far);
    }
}
"""

#: A quad's corners (two triangles as a strip).
_QUAD = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]], dtype=np.float32)


def _box() -> np.ndarray:
    """A unit box ([-1, 1] on each axis) as 36 vertices, each its corner
    and its face's normal (axis units), counter-clockwise from outside."""
    rows = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            n = np.zeros(3)
            n[axis] = sign
            a, b = [(axis + 1) % 3, (axis + 2) % 3]
            corners = []
            for da, db in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                c = np.zeros(3)
                c[axis] = sign
                c[a], c[b] = da, db
                corners.append(c)
            if sign < 0:
                corners = corners[::-1]
            for i, j, k in ((0, 1, 2), (0, 2, 3)):
                for c in (corners[i], corners[j], corners[k]):
                    rows.append([*c, *n])
    return np.asarray(rows, dtype=np.float32)


_BOX = _box()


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
    """Per-vertex normals (``viz.meeg3d.vertex_normals``)."""
    from ....viz.meeg3d import vertex_normals

    return vertex_normals(vertices, triangles)


def outward(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """``triangles`` wound counter-clockwise seen from outside (normals away
    from the surface's centre): the far side of glass is then the faces
    turned away from the camera, which is how it is drawn first."""
    v = np.asarray(vertices, dtype=float)
    t = np.asarray(triangles, dtype=int)
    faces = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    middle = (v[t[:, 0]] + v[t[:, 1]] + v[t[:, 2]]) / 3.0 - v.mean(axis=0)
    if float(np.einsum("ij,ij->i", faces, middle).sum()) < 0:
        return t[:, ::-1].copy()
    return t


#: The default look of the view: what is shown (``SensorView``'s 3-D fields).
SHOW = {"sensors": True, "helmet": True, "head": True, "head_points": True,
        "fiducials": True, "coils": True, "cube": True, "names": False, "opaque": False}


class MeegView3D(QOpenGLWidget):
    """The 3-D view of one recording's sensors."""

    #: A sensor was clicked: its channel names.
    clicked = pyqtSignal(tuple)
    #: A click on the head or the T1w scalp while placing a point
    #: (``placing`` set): the point, in the scene's frame.
    surface_clicked = pyqtSignal(object)

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.setFormat(surface_format())
        self.ctx = ctx
        self.camera = Camera()
        self.scene: Optional[Scene3D] = None
        #: One RGBA (0 to 1) per ``scene.items``.
        self.colours = np.zeros((0, 4), dtype=np.float32)
        self.bad: set[str] = set()
        self.focus: Optional[str] = None
        self.show = dict(SHOW)
        #: Per ``scene.items``, the label drawn with "names" on.
        self.labels: list[str] = []
        #: Painted over the render last: ``overlay(painter, width, height)``
        #: (the panel's colour bar and caption).
        self.overlay = None
        #: Pixels kept free on the right for the overlay's colour bar: the
        #: render fits the rest.
        self.reserve_right = 0
        #: What a hovered sensor says: ``describe(name)`` (its value), else
        #: its name.
        self.describe = None
        #: Per vertex RGBA (0 to 1) of ``scene.field_surface``: the field
        #: painted on it; None draws it plain.
        self.surface_colours: Optional[np.ndarray] = None
        #: The sensors' size as a share of their own (smaller, as dots, when
        #: the field is painted on the surface).
        self.sensor_scale = 1.0
        #: Extra surfaces (the T1w's scalp): ``(mesh, rgba)`` each, drawn
        #: solid unless its alpha is below 1.
        self.extra: list[tuple[Mesh, tuple]] = []
        #: Extra points (the T1w's fiducials, head points coloured by their
        #: distance to the scalp): ``(Points, rgba per point or one rgba)``.
        self.extra_points: list[tuple] = []
        #: Placing a point on a surface (coregistration): clicks are not
        #: sensor clicks; ``surface_clicked`` reports where.
        self.placing = False
        self.gl_ok = False
        self.gl_error = ""
        #: What must go to the GPU before the next frame: the spheres and
        #: tiles (their colours change with every cursor move), the surfaces
        #: (only when a surface or its colours change).
        self._dirty = True
        self._dirty_meshes = True
        self._press: Optional[QPointF] = None
        self._moved = False
        self._meshes: list[dict] = []
        self.setMouseTracking(True)
        self.setMinimumSize(fonts.px(120), fonts.px(120))

    # -- content -------------------------------------------------------------

    def set_scene(self, scene: Optional[Scene3D]) -> None:
        if scene is not self.scene:
            self.scene = scene
            self._dirty = self._dirty_meshes = True
            self.update()

    def set_colours(self, colours) -> None:
        """One RGBA (0 to 1) per item of the scene (``scene.items``)."""
        self.colours = np.asarray(colours, dtype=np.float32).reshape(-1, 4)
        self._dirty = True
        self.update()

    def set_surface_colours(self, colours) -> None:
        if colours is None and self.surface_colours is None:
            return
        self.surface_colours = None if colours is None else \
            np.asarray(colours, dtype=np.float32).reshape(-1, 4)
        self._dirty_meshes = True
        self.update()

    def set_show(self, **show) -> None:
        """What is drawn (keys of :data:`SHOW`)."""
        new = {**self.show, **{k: bool(v) for k, v in show.items() if k in SHOW}}
        if new != self.show:
            self.show = new
            self._dirty = self._dirty_meshes = True
            self.update()

    def set_extra(self, meshes=(), points=()) -> None:
        meshes, points = list(meshes), list(points)
        if not meshes and not points and not self.extra and not self.extra_points:
            return
        self.extra = meshes
        self.extra_points = points
        self._dirty = self._dirty_meshes = True
        self.update()

    def retheme(self) -> None:
        """The theme changed: the glass's, the head's and the points'
        colours come from it, so everything goes to the GPU again."""
        self._dirty = self._dirty_meshes = True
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
            self._tile_prog = self._program(_TILE_VERT, _TILE_FRAG)
            self._mesh_prog = self._program(_MESH_VERT, _MESH_FRAG)
            # Spheres: a quad, instanced (centre 3, colour 4, radius 1).
            self._sphere_vao = GL.glGenVertexArrays(1)
            self._quad_vbo, self._inst_vbo = GL.glGenBuffers(2)
            GL.glBindVertexArray(self._sphere_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._quad_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, _QUAD.nbytes, _QUAD, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 8, None)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._inst_vbo)
            self._attributes([(1, 3), (2, 4), (3, 1)], instanced=True)
            # Tiles: a box, instanced (centre, u, v, w, colour).
            self._tile_vao = GL.glGenVertexArrays(1)
            self._box_vbo, self._tile_vbo = GL.glGenBuffers(2)
            GL.glBindVertexArray(self._tile_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._box_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, _BOX.nbytes, _BOX, GL.GL_STATIC_DRAW)
            self._attributes([(0, 3), (1, 3)], instanced=False)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._tile_vbo)
            self._attributes([(2, 3), (3, 3), (4, 3), (5, 3), (6, 4)], instanced=True)
            GL.glBindVertexArray(0)
            self._init_cube()
            self._instances = 0
            self._tiles = 0
            self._meshes = []
            self._dirty = self._dirty_meshes = True
            self.gl_ok = True
        except Exception as exc:  # noqa: BLE001 - said, not fatal: the 2-D map stays
            self.gl_ok = False
            self.gl_error = str(exc)
            log.warning("MEG/EEG 3-D initialisation failed: %s", exc)

    def _attributes(self, layout, *, instanced: bool) -> None:
        """Interleaved float attributes ``[(location, size), ...]`` of the
        bound buffer."""
        stride = 4 * sum(size for _loc, size in layout)
        offset = 0
        for loc, size in layout:
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, size, GL.GL_FLOAT, GL.GL_FALSE, stride,
                                     ctypes.c_void_p(offset) if offset else None)
            if instanced:
                GL.glVertexAttribDivisor(loc, 1)
            offset += 4 * size

    def _init_cube(self) -> None:
        """The MRI renderer's orientation cube: its geometry, letters and
        shaders, so both 3-D views show the same cube."""
        from ...viz.canvases.render import _CUBE_FRAG, _CUBE_VERT, make_cube_atlas
        from ....viz import render3d

        self._cube_prog = self._program(_CUBE_VERT, _CUBE_FRAG)
        geo = render3d.cube_geometry()
        self._cube_nverts = geo.shape[0]
        self._cube_vao = GL.glGenVertexArrays(1)
        self._cube_vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._cube_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._cube_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, geo.nbytes, geo, GL.GL_STATIC_DRAW)
        self._attributes([(0, 3), (1, 3), (2, 2)], instanced=False)
        GL.glBindVertexArray(0)
        atlas = make_cube_atlas(96)
        self._cube_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._cube_tex)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        for name, value in ((GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE),
                            (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE),
                            (GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR),
                            (GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, name, value)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, atlas.shape[1], atlas.shape[0],
                        0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(atlas))
        # Back to the default: QPainter's glyph cache uploads with it, and
        # left at 1 every painted letter came out sheared.
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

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

    def item_colours(self) -> np.ndarray:
        """One RGBA per ``scene.items``: as set, bad sensors in the error
        colour."""
        scene, theme = self.scene, self.ctx.theme
        names = scene.items
        n = len(names)
        colours = self.colours if len(self.colours) == n else \
            np.tile(np.array(_rgba(theme.plot_foreground, 0.9), np.float32), (n, 1))
        colours = np.array(colours, dtype=np.float32)
        bad = np.array(_rgba(theme.token("error", "#f85149")), np.float32)
        for k, name in enumerate(names):
            if any(part in self.bad for part in name.split("/")):
                colours[k] = bad
        return colours

    def _sphere_rows(self, colours: np.ndarray) -> np.ndarray:
        scene, theme, show = self.scene, self.ctx.theme, self.show
        rows = []
        if show["sensors"]:
            for k, p in enumerate(scene.sensors.positions):
                rows.append([*p, *colours[k], scene.sensors.radius * self.sensor_scale])
        if show["head_points"]:
            dim = _rgba(theme.dim, 1.0)
            rows += [[*p, *dim, scene.head_points.radius] for p in scene.head_points.positions]
        if show["fiducials"]:
            accent = _rgba(theme.accent)
            rows += [[*p, *accent, scene.landmarks.radius] for p in scene.landmarks.positions]
        if show["coils"]:
            coil = _rgba(theme.token("warning", "#d29922"))
            rows += [[*p, *coil, scene.coils.radius] for p in scene.coils.positions]
        for points, colour in self.extra_points:
            col = np.asarray(colour, dtype=float).reshape(-1, 4)
            for k, p in enumerate(points.positions):
                rows.append([*p, *col[k % len(col)], points.radius])
        return np.asarray(rows, dtype=np.float32).reshape(-1, 8)

    def _tile_rows(self, colours: np.ndarray) -> np.ndarray:
        scene = self.scene
        tiles = scene.tiles
        if not self.show["sensors"] or not len(tiles):
            return np.zeros((0, 16), dtype=np.float32)
        offset = len(scene.sensors.names)
        scale = self.sensor_scale
        return np.ascontiguousarray(np.hstack([
            tiles.centres, tiles.u * scale, tiles.v * scale, tiles.w,
            colours[offset:offset + len(tiles)]]), dtype=np.float32)

    def _surfaces(self) -> list[dict]:
        """Every surface to draw: ``mesh``, per-vertex ``colours`` or None,
        ``colour`` (rgba), ``solid``."""
        scene, theme, show = self.scene, self.ctx.theme, self.show
        out = []
        field_mesh = scene.field_surface
        field_on = (self.surface_colours is not None and field_mesh is not None
                    and len(self.surface_colours) == len(field_mesh.vertices))
        if scene.head is not None and show["head"]:
            skin = _rgba(theme.plot_foreground, 1.0)
            mix = 0.55 if theme.dark else 0.62
            base = np.asarray(_rgba(theme.plot_background))
            tone = tuple(base[:3] * mix + np.asarray(skin[:3]) * (1 - mix)) + (1.0,)
            out.append({"mesh": scene.head, "solid": True, "colour": tone,
                        "colours": self.surface_colours if (field_on and field_mesh
                                                            is scene.head) else None})
        for mesh, rgba in self.extra:
            out.append({"mesh": mesh, "solid": rgba[3] >= 1.0, "colour": tuple(rgba),
                        "colours": None})
        if scene.helmet is not None and show["helmet"]:
            glass = _rgba(theme.plot_foreground, 0.28 if theme.dark else 0.22)
            solid = show["opaque"]
            colour = glass if not solid else tuple(
                np.asarray(_rgba(theme.plot_foreground))[:3] * 0.55
                + np.asarray(_rgba(theme.plot_background))[:3] * 0.45) + (1.0,)
            out.append({"mesh": scene.helmet, "solid": solid, "colour": colour,
                        "colours": self.surface_colours if (field_on and field_mesh
                                                            is scene.helmet) else None})
        return out

    def _upload(self) -> None:
        """The spheres and tiles to the GPU (cheap: a few hundred rows)."""
        colours = self.item_colours()
        data = self._sphere_rows(colours)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._inst_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data if data.size else None,
                        GL.GL_DYNAMIC_DRAW)
        self._instances = int(data.shape[0])
        tiles = self._tile_rows(colours)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._tile_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, tiles.nbytes, tiles if tiles.size else None,
                        GL.GL_DYNAMIC_DRAW)
        self._tiles = int(tiles.shape[0])
        self._dirty = False

    def _geometry(self, mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
        """A surface's outward triangles and normals, worked out once per
        surface (they were, on every cursor move, most of its cost)."""
        cache = self.__dict__.setdefault("_geometry_cache", {})
        hit = cache.get(id(mesh))
        if hit is None or hit[0] is not mesh:
            v = np.asarray(mesh.vertices, dtype=np.float32)
            tri = np.ascontiguousarray(outward(v, mesh.triangles), dtype=np.uint32)
            nrm = mesh_normals(v, tri).astype(np.float32)
            # The mesh itself is kept: an id is reused once its object dies.
            hit = (mesh, tri, np.hstack([v, nrm]))
            cache[id(mesh)] = hit
            if len(cache) > 16:
                cache.pop(next(iter(cache)))
        return hit[1], hit[2]

    def _upload_meshes(self) -> None:
        """The surfaces to the GPU: one whose geometry and colours are what
        is already uploaded is kept (the scalp, the head), only one whose
        colours changed (the field on the helmet) goes again."""
        old = {entry["key"]: entry for entry in self._meshes}
        kept: list[dict] = []
        for surface in self._surfaces():
            mesh = surface["mesh"]
            per_vertex = surface["colours"]
            key = (id(mesh), id(per_vertex) if per_vertex is not None else None)
            entry = old.pop(key, None)
            if entry is None or entry["mesh"] is not mesh or entry["colours"] is not per_vertex:
                if entry is not None:
                    old[("stale", id(entry))] = entry
                tri, geometry = self._geometry(mesh)
                colours_v = (per_vertex if per_vertex is not None
                             else np.zeros((len(geometry), 4), dtype=np.float32))
                inter = np.ascontiguousarray(np.hstack([geometry, colours_v]), dtype=np.float32)
                vao = GL.glGenVertexArrays(1)
                vbo, ebo = GL.glGenBuffers(2)
                GL.glBindVertexArray(vao)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
                GL.glBufferData(GL.GL_ARRAY_BUFFER, inter.nbytes, inter, GL.GL_STATIC_DRAW)
                self._attributes([(0, 3), (1, 3), (2, 4)], instanced=False)
                GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, ebo)
                GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, tri.nbytes, tri, GL.GL_STATIC_DRAW)
                GL.glBindVertexArray(0)
                entry = {"vao": vao, "vbo": vbo, "ebo": ebo, "count": int(tri.size),
                         "key": key, "mesh": mesh, "colours": per_vertex}
            entry.update(solid=surface["solid"], colour=surface["colour"],
                         field=per_vertex is not None)
            kept.append(entry)
        for entry in old.values():
            GL.glDeleteVertexArrays(1, [entry["vao"]])
            GL.glDeleteBuffers(2, [entry["vbo"], entry["ebo"]])
        self._meshes = kept
        self._dirty_meshes = False

    def render_width(self) -> int:
        return max(1, self.width() - int(self.reserve_right))

    def matrices(self) -> tuple[np.ndarray, np.ndarray]:
        aspect = self.render_width() / max(self.height(), 1)
        return self.camera.matrices(self.scene, aspect)

    def _common(self, prog, view, proj) -> None:
        theme = self.ctx.theme
        u = lambda n: GL.glGetUniformLocation(prog, n)  # noqa: E731
        GL.glUniformMatrix4fv(u("uView"), 1, GL.GL_TRUE, view.astype(np.float32))
        GL.glUniformMatrix4fv(u("uProj"), 1, GL.GL_TRUE, proj.astype(np.float32))
        GL.glUniform3f(u("uLight"), 0.35, 0.55, 1.0)
        distance = self.camera.distance(self.scene, self.render_width() / max(self.height(), 1))
        extent = self.scene.extent
        GL.glUniform2f(u("uFog"), distance - 0.3 * extent, distance + 0.9 * extent)
        GL.glUniform3f(u("uFogColour"), *_rgba(theme.plot_background)[:3])
        GL.glUniform1f(u("uFogAmount"), 0.6)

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
        if self.scene is None:
            return
        if self._dirty:
            self._upload()
        if self._dirty_meshes:
            self._upload_meshes()
        view, proj = self.matrices()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
        # Solid first: spheres, tiles, solid surfaces.
        if self._instances:
            GL.glUseProgram(self._sphere_prog)
            self._common(self._sphere_prog, view, proj)
            GL.glBindVertexArray(self._sphere_vao)
            GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, self._instances)
        if self._tiles:
            GL.glUseProgram(self._tile_prog)
            self._common(self._tile_prog, view, proj)
            GL.glBindVertexArray(self._tile_vao)
            GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, len(_BOX), self._tiles)
        if self._meshes:
            GL.glUseProgram(self._mesh_prog)
            self._common(self._mesh_prog, view, proj)
            m = lambda n: GL.glGetUniformLocation(self._mesh_prog, n)  # noqa: E731
            for entry in self._meshes:
                if not entry["solid"]:
                    continue
                GL.glUniform4f(m("uColour"), *entry["colour"])
                GL.glUniform1i(m("uMode"), 2)
                GL.glUniform1i(m("uVertexColour"), 1 if entry["field"] else 0)
                GL.glUniform1i(m("uFar"), 0)
                GL.glBindVertexArray(entry["vao"])
                GL.glDrawElements(GL.GL_TRIANGLES, entry["count"], GL.GL_UNSIGNED_INT, None)
            # Then glass: blended, without writing depth, the far side first
            # and dimmer.
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            GL.glEnable(GL.GL_CULL_FACE)
            for entry in self._meshes:
                if entry["solid"]:
                    continue
                GL.glUniform4f(m("uColour"), *entry["colour"])
                GL.glUniform1i(m("uMode"), 1 if entry["field"] else 0)
                GL.glUniform1i(m("uVertexColour"), 1 if entry["field"] else 0)
                GL.glBindVertexArray(entry["vao"])
                for far in (1, 0):
                    # Culling the faces turned TOWARDS the camera leaves the
                    # far side, drawn first.
                    GL.glCullFace(GL.GL_FRONT if far else GL.GL_BACK)
                    GL.glUniform1i(m("uFar"), far)
                    GL.glDrawElements(GL.GL_TRIANGLES, entry["count"], GL.GL_UNSIGNED_INT,
                                      None)
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)
        if self.show["cube"]:
            self._draw_cube(view, dpr)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        # The state QPainter expects (it paints with GL on this widget).
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glViewport(0, 0, int(self.width() * dpr), int(self.height() * dpr))
        self._paint_labels(view, proj)
        self._opaque_alpha(dpr)

    def _opaque_alpha(self, dpr: float) -> None:
        """Every pixel's alpha back to 1. Qt composes a GL widget by its
        alpha: glass blended over the background, and text painted with
        alpha, left the frame partly transparent, and on a light theme what
        showed through was garbage (red, yellow and cyan between the tiles)."""
        GL.glViewport(0, 0, int(self.width() * dpr), int(self.height() * dpr))
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_TRUE)
        GL.glClearColor(0.0, 0.0, 0.0, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)

    def cube_size(self) -> int:
        """The orientation cube's side in pixels: the MRI viewer's 96, less
        in a small view."""
        return int(min(96, 0.18 * min(self.render_width(), self.height())))

    def _draw_cube(self, view: np.ndarray, dpr: float) -> None:
        from ....viz import render3d

        s = int(self.cube_size() * dpr)
        GL.glViewport(int(8 * dpr), int(8 * dpr), s, s)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glUseProgram(self._cube_prog)
        proj = render3d.ortho(1.0, 1.0, -4.0, 4.0)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._cube_prog, "uProj"), 1,
                              GL.GL_TRUE, np.ascontiguousarray(proj, np.float32))
        GL.glUniformMatrix3fv(GL.glGetUniformLocation(self._cube_prog, "uRot"), 1,
                              GL.GL_TRUE, np.ascontiguousarray(view[:3, :3], np.float32))
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._cube_tex)
        GL.glUniform1i(GL.glGetUniformLocation(self._cube_prog, "uAtlas"), 0)
        GL.glBindVertexArray(self._cube_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, self._cube_nverts)
        GL.glBindVertexArray(0)
        GL.glViewport(0, 0, int(self.render_width() * dpr), int(self.height() * dpr))

    # -- labels ----------------------------------------------------------------

    def facing_items(self, view: np.ndarray) -> np.ndarray:
        """Which of ``scene.items`` face the camera (their names are drawn;
        the far side's would read through the head)."""
        scene = self.scene
        eye = np.linalg.inv(view)[:3, 3]
        spheres = scene.sensors.positions.reshape(-1, 3)
        normals = np.vstack([spheres - scene.centre,
                             scene.tiles.w.reshape(-1, 3)])
        where = scene.item_positions
        return np.einsum("ij,ij->i", normals, eye - where) > 0

    def _paint_labels(self, view, proj) -> None:
        """The fiducials' names, the channel names, the outlined sensor and
        the overlay, painted over the render."""
        scene, theme = self.scene, self.ctx.theme
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.render_width(), self.height()
        if self.show["names"] and self.show["sensors"] and len(self.labels) == len(scene.items):
            self._paint_names(p, view, proj, w, h)
        p.setFont(fonts.font(fonts.SMALL_PX, bold=True))
        eye = np.linalg.inv(view)[:3, 3]

        def seen(positions) -> np.ndarray:
            # A point on the far side of the head: its name would read
            # through the head (the left ear's over the nose).
            pts = np.asarray(positions, dtype=float).reshape(-1, 3)
            return np.einsum("ij,ij->i", pts - scene.centre, eye - pts) > 0

        if self.show["fiducials"] and len(scene.landmarks.positions):
            px, _d = project(scene.landmarks.positions, view, proj, w, h)
            p.setPen(QColor(*parse_colour(theme.accent)))
            for (x, y), name, ok in zip(px, scene.landmarks.names,
                                        seen(scene.landmarks.positions)):
                if ok:
                    p.drawText(QPointF(float(x) + fonts.px(6), float(y) - fonts.px(4)), name)
        for points, colour in self.extra_points:
            if not points.names:
                continue
            px, _d = project(points.positions, view, proj, w, h)
            col = np.asarray(colour, dtype=float).reshape(-1, 4)[0]
            p.setPen(QColor.fromRgbF(*col[:3]))
            for (x, y), name, ok in zip(px, points.names, seen(points.positions)):
                if ok:
                    p.drawText(QPointF(float(x) + fonts.px(6), float(y) + fonts.px(12)), name)
        if self.focus is not None and len(scene.items):
            names = list(scene.items)
            positions = scene.item_positions
            pen = QPen(QColor(*parse_colour(theme.accent)))
            pen.setWidthF(2.0)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for k, n in enumerate(names):
                if self.focus in n.split("/"):
                    where, _d = project(positions[k:k + 1], view, proj, w, h)
                    p.drawEllipse(QPointF(float(where[0, 0]), float(where[0, 1])),
                                  fonts.px(9), fonts.px(9))
        if self.overlay is not None:
            self.overlay(p, self.width(), h)
        p.end()

    def _paint_names(self, p: QPainter, view, proj, w: int, h: int) -> None:
        """Each facing sensor's label beside it, nearest first, skipping one
        that would overlap a label already drawn."""
        scene, theme = self.scene, self.ctx.theme
        p.setFont(fonts.font(fonts.SMALL_PX))
        metrics = p.fontMetrics()
        px, depth = project(scene.item_positions, view, proj, w, h)
        facing = self.facing_items(view)
        # Only the mapped type's names: the other type's would double them.
        mapped = np.array([True] * len(scene.sensors.names)
                          + [k == scene.kind for k in scene.tiles.kinds], dtype=bool)
        order = np.argsort(depth)
        taken: list[QRectF] = []
        ink = QColor(*parse_colour(theme.plot_foreground))
        halo = QColor(*parse_colour(theme.plot_background))
        halo.setAlpha(170)
        for k in order:
            if not facing[k] or not mapped[k]:
                continue
            text = self.labels[k]
            if not text:
                continue
            x, y = float(px[k, 0]), float(px[k, 1])
            width = metrics.horizontalAdvance(text)
            rect = QRectF(x - width / 2.0 - 2, y + fonts.px(5), width + 4, metrics.height())
            if any(rect.intersects(r) for r in taken):
                continue
            taken.append(rect)
            # On a halo of the background, as on the map: over a pale tile
            # the bare letters did not read.
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(halo)
            p.drawRoundedRect(rect, 3, 3)
            p.setPen(ink)
            p.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), text)
        p.setBrush(Qt.BrushStyle.NoBrush)

    # -- gestures --------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = event.position()
            self._moved = False

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._press is None or not (event.buttons() & Qt.MouseButton.LeftButton):
            if self.placing:
                return
            k = self.sensor_at(event.position().x(), event.position().y())
            if k is None:
                QToolTip.hideText()
            else:
                name = self.scene.items[k]
                text = self.describe(name) if self.describe is not None else name
                QToolTip.showText(event.globalPosition().toPoint(), text, self)
            return
        pos = event.position()
        dx, dy = pos.x() - self._press.x(), pos.y() - self._press.y()
        if abs(dx) + abs(dy) > 2:
            self._moved = True
        self.camera.drag(dx, dy)
        self._press = pos
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._press is not None \
                and not self._moved and self.scene is not None:
            x, y = event.position().x(), event.position().y()
            if self.placing:
                point = self.surface_at(x, y)
                if point is not None:
                    self.surface_clicked.emit(point)
            else:
                k = self.sensor_at(x, y)
                if k is not None:
                    self.clicked.emit(tuple(self.scene.items[k].split("/")))
        self._press = None

    def sensor_at(self, x: float, y: float) -> Optional[int]:
        """The sensor under the pointer, as an index into ``scene.items``."""
        if self.scene is None or not self.show["sensors"]:
            return None
        view, proj = self.matrices()
        return pick_item(self.scene, view, proj, self.render_width(), self.height(), x, y,
                         fonts.px(10))

    def surface_at(self, x: float, y: float) -> Optional[np.ndarray]:
        """Where the pointer meets the first extra surface (the T1w's scalp),
        else the head."""
        if self.scene is None:
            return None
        view, proj = self.matrices()
        meshes = [m for m, _c in self.extra] + ([self.scene.head] if self.scene.head else [])
        for mesh in meshes:
            point = pick_surface(mesh, view, proj, self.render_width(), self.height(), x, y)
            if point is not None:
                return point
        return None

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = event.angleDelta().y() / 120.0
        self.camera.zoom_by(1.15 ** steps)
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.camera = Camera()
        self.update()


__all__ = ["MeegView3D", "SHOW", "mesh_normals", "outward"]
