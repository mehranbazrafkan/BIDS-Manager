"""Coregistration of a MEG or EEG recording with the participant's T1w
(round 2 of the sensor maps, request 11). Qt-free; no FreeSurfer, no new
dependency.

1. **The scalp** of the T1w (:func:`scalp_surface`): the head is told from
   the air by a threshold (Otsu's, between the background and tissue), the
   largest connected part kept; then, in each direction from the head's
   centre, the outermost head voxel is the scalp. A head is star-shaped
   about its centre (one radius per direction), so this is a surface of
   radii, smoothed a little against the voxels' steps; directions past the
   top of the neck are left out.
2. **Fiducials on the T1w**: read from the T1w sidecar's
   ``AnatomicalLandmarkCoordinates`` (voxel indices, as BIDS records them)
   or placed by the user on the scalp; :func:`landmarks_to_voxels` writes
   them back.
3. **The fit**: the rigid transform from the head frame (the digitisation:
   NAS, LPA, RPA, head points) to the T1w's scanner space. :func:`fit_points`
   puts the MEG fiducials on the MRI ones (least squares); :func:`icp` then
   moves the digitised head points onto the scalp, point to plane, with the
   fiducial pairs weighted, as MNE's coregistration does (nasion weighted 10
   by default). :func:`estimate` finds the transform from the head shape
   alone (no MRI fiducials yet): several starting rotations, the best kept.
4. **Saved as BIDS records it**: the T1w's landmarks are the MEG fiducials
   carried into the T1w by the fitted transform (what
   ``mne_bids.get_anat_landmarks`` writes), so the fiducial fit of any tool
   (``mne_bids.get_head_mri_trans``) gives back this transform.

Everything is in metres; a transform is a 4 x 4 matrix acting on column
vectors (head frame to scanner RAS).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

from ..meeg3d import Mesh, cap_directions, cap_triangles, vertex_normals

#: The landmarks a coregistration uses, in the order BIDS and MNE name them.
FIDUCIALS = ("NAS", "LPA", "RPA")
#: The scalp surface: rings and segments of directions, down to this polar
#: angle from the top (radians; 140 degrees: below the ears and the jaw.
#: 120 degrees stopped above the preauricular points, where a click to place
#: one found no scalp; on MNE's sample the head points fit best at 140).
SCALP_RINGS = 100
SCALP_SEGMENTS = 180
SCALP_POLAR = 2.45
#: The head's centre is the centroid of its top part (metres from the top):
#: the neck and shoulders, which a scan may or may not hold, do not move it.
CENTRE_DEPTH = 0.16
#: Radii more than this share above the median are a ray that left the head
#: (the neck, a shoulder, an artefact) and are filled from their neighbours.
RADIUS_JUMP = 0.35
#: MNE's default weights (``mne coreg``): the nasion pulls 10 head points'
#: worth, each preauricular point one.
FIDUCIAL_WEIGHTS = {"NAS": 10.0, "LPA": 1.0, "RPA": 1.0}
#: ICP leaves out head points further than this from the scalp (m): a point
#: on the nose tip a defaced T1w has lost, a digitiser slip.
OUTLIER_DISTANCE = 0.01


@dataclass(frozen=True, eq=False)
class Scalp:
    """The T1w's scalp, in its scanner space (metres)."""

    mesh: Mesh
    normals: np.ndarray
    centre: np.ndarray
    #: The intensity that separates the head from the air.
    threshold: float
    #: The image's voxel-to-scanner affine (millimetres, as stored).
    affine: np.ndarray


# -- the image --------------------------------------------------------------------


def read_image(path) -> tuple[np.ndarray, np.ndarray]:
    """``(data, affine)`` of a NIfTI or MGZ image: the first volume as
    float32, the voxel-to-scanner affine in millimetres."""
    import nibabel as nib

    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim > 3:
        data = data[..., 0]
    return np.asarray(data, dtype=np.float32), np.asarray(img.affine, dtype=float)


def otsu(values, bins: int = 256) -> float:
    """Otsu's threshold of ``values``: the split that best separates two
    classes (the background and the head)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return 0.0
    hist, edges = np.histogram(v, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2.0
    weight = np.cumsum(hist).astype(float)
    total = weight[-1]
    mean = np.cumsum(hist * centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mean[-1] * weight - mean * total) ** 2 / (weight * (total - weight))
    between[~np.isfinite(between)] = 0.0
    # Two classes with an empty gap between them score the same at every
    # threshold in the gap: the middle of that plateau, not its first bin
    # (just above the background).
    best = float(between.max())
    ties = np.flatnonzero(between >= best * (1.0 - 1e-9))
    return float(centres[ties].mean())


def head_mask(data: np.ndarray, threshold: Optional[float] = None) -> tuple[np.ndarray, float]:
    """The head: voxels above the threshold (Otsu's of a sample by default),
    the largest connected part only (noise and ghosts in the air left out),
    its inside filled. Returns the mask and the threshold."""
    from scipy import ndimage

    if threshold is None:
        sample = data[::2, ::2, ::2]
        # The upper tail (vessels, fat) would pull the split up: Otsu over
        # the range that holds almost everything.
        top = float(np.percentile(sample, 99.5))
        threshold = otsu(np.clip(sample, None, top))
    mask = data > threshold
    labels, count = ndimage.label(mask)
    if count > 1:
        sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
        mask = labels == (1 + int(np.argmax(sizes)))
    return mask, float(threshold)


def _world_mm(affine: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    return (affine[:3, :3] @ np.asarray(ijk, dtype=float).T).T + affine[:3, 3]


def scalp_surface(data: np.ndarray, affine: np.ndarray, *, threshold: Optional[float] = None,
                  rings: int = SCALP_RINGS, segments: int = SCALP_SEGMENTS,
                  polar_max: float = SCALP_POLAR) -> Scalp:
    """The scalp of the head in ``data`` (affine in mm), as a surface of
    radii about the head's centre, in metres."""
    from scipy import ndimage

    zoom = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    # Fine voxels are halved first: a 1 mm scan's scalp at 2 mm, smoothed,
    # is within a millimetre and costs an eighth.
    step = 2 if float(zoom.max()) < 1.5 else 1
    small = data[::step, ::step, ::step]
    small_affine = affine.copy()
    small_affine[:3, :3] = affine[:3, :3] * step
    mask, threshold = head_mask(small, threshold)
    ijk = np.argwhere(mask)
    if not len(ijk):
        raise ValueError("no head found in the image")
    world = _world_mm(small_affine, ijk)
    top = float(world[:, 2].max())
    upper = world[world[:, 2] >= top - CENTRE_DEPTH * 1000.0]
    centre_mm = upper.mean(axis=0)
    # Rays from the centre: the outermost head voxel along each.
    directions = cap_directions(polar_max, rings, segments)
    voxel_mm = float(np.sqrt((small_affine[:3, :3] ** 2).sum(axis=0)).min())
    reach = 160.0
    radii_mm = np.arange(0.0, reach, voxel_mm * 0.5)
    inverse = np.linalg.inv(small_affine)
    hits = np.zeros(len(directions))
    chunk = 2048
    for start in range(0, len(directions), chunk):
        d = directions[start:start + chunk]
        pts = centre_mm + d[:, None, :] * radii_mm[None, :, None]          # (k, r, 3)
        vox = pts.reshape(-1, 3) @ inverse[:3, :3].T + inverse[:3, 3]
        inside = ndimage.map_coordinates(mask.astype(np.uint8), vox.T, order=0, mode="constant",
                                         cval=0).reshape(len(d), len(radii_mm)) > 0
        any_hit = inside.any(axis=1)
        last = len(radii_mm) - 1 - np.argmax(inside[:, ::-1], axis=1)
        hits[start:start + chunk] = np.where(any_hit, radii_mm[last], np.nan)
    grid = hits.reshape(rings + 1, segments)
    grid = _clean_radii(grid)
    radii_m = grid.reshape(-1) / 1000.0
    vertices = centre_mm / 1000.0 + directions * radii_m[:, None]
    triangles = cap_triangles(rings, segments)
    normals = vertex_normals(vertices, triangles)
    # Outwards: away from the centre.
    if float(np.einsum("ij,ij->i", normals, vertices - centre_mm / 1000.0).sum()) < 0:
        normals = -normals
    return Scalp(Mesh(vertices, triangles, "scalp"), normals, centre_mm / 1000.0, threshold,
                 np.asarray(affine, dtype=float))


def _clean_radii(grid: np.ndarray) -> np.ndarray:
    """Radii by ring and segment: rays that found no head or left it (a
    jump above the median) filled from their ring, then a median and a
    Gaussian over the grid (wrapping round each ring) against the voxels'
    steps."""
    from scipy import ndimage

    g = np.array(grid, dtype=float)
    median = float(np.nanmedian(g))
    g[~np.isfinite(g) | (g > median * (1.0 + RADIUS_JUMP))] = np.nan
    for i in range(g.shape[0]):
        row = g[i]
        bad = ~np.isfinite(row)
        if bad.all():
            g[i] = g[i - 1] if i else median
            continue
        if bad.any():
            x = np.arange(len(row))
            good = ~bad
            g[i, bad] = np.interp(x[bad], x[good], row[good], period=len(row))
    # The median takes one mode only: the rings wrap, padded by hand.
    padded = np.pad(np.pad(g, ((0, 0), (2, 2)), mode="wrap"), ((2, 2), (0, 0)), mode="edge")
    g = ndimage.median_filter(padded, size=3)[2:-2, 2:-2]
    return ndimage.gaussian_filter(g, sigma=0.8, mode=("nearest", "wrap"))


# -- the T1w as a volume -------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Volume:
    """A T1w ready to draw: 8-bit intensities (voxel order), its affine
    (voxel to scanner, mm), the head's threshold on the 8-bit scale."""

    data: np.ndarray                           # (X, Y, Z) uint8
    affine: np.ndarray                         # 4 x 4, mm
    iso: float                                 # 0 to 1: the skin's level
    #: The intensity the 8-bit scale's top stands for.
    top: float = 1.0


#: A volume is drawn from at most this many voxels a side.
VOLUME_MAX = 256


def prepare_volume(data: np.ndarray, affine: np.ndarray, threshold: float,
                   brain: Optional[np.ndarray] = None) -> Volume:
    """``data`` as 8 bits (its 99.5th percentile the top), halved while a
    side is over :data:`VOLUME_MAX`; with ``brain`` (a mask on the same grid)
    only the brain is kept, its level the grey matter's (Otsu inside it)."""
    d = np.asarray(data, dtype=np.float32)
    a = np.asarray(affine, dtype=float).copy()
    mask = None if brain is None else np.asarray(brain) > 0
    while max(d.shape) > VOLUME_MAX:
        d = d[::2, ::2, ::2]
        if mask is not None:
            mask = mask[::2, ::2, ::2]
        a[:3, :3] = a[:3, :3] * 2.0
    top = float(np.percentile(d[d > 0], 99.5)) if (d > 0).any() else 1.0
    level = float(threshold)
    if mask is not None:
        d = np.where(mask, d, 0.0)
        inside = d[mask]
        level = otsu(inside) * 0.8 if inside.size else level
    u8 = np.clip(d / max(top, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    return Volume(u8, a, float(np.clip(level / max(top, 1e-6), 0.02, 0.98)), top)


def texture_matrix(volume: Volume, to_scanner: np.ndarray) -> np.ndarray:
    """The 4 x 4 matrix from the frame drawn (metres; ``to_scanner`` carries
    it to the scanner's) to the volume's texture coordinates (0 to 1 over
    the voxels' extent)."""
    size = np.asarray(volume.data.shape[:3], dtype=float)
    to_voxel = np.linalg.inv(volume.affine) @ np.diag([1000.0, 1000.0, 1000.0, 1.0])
    to_tex = np.diag([*(1.0 / size), 1.0])
    to_tex[:3, 3] = 0.5 / size
    return to_tex @ to_voxel @ np.asarray(to_scanner, dtype=float)


def volume_corners(volume: Volume, to_scanner: np.ndarray) -> np.ndarray:
    """The volume's eight corners in the frame drawn (metres)."""
    size = np.asarray(volume.data.shape[:3], dtype=float)
    ijk = np.array([[i, j, k] for i in (-0.5, size[0] - 0.5) for j in (-0.5, size[1] - 0.5)
                    for k in (-0.5, size[2] - 0.5)])
    scanner = (_world_mm(volume.affine, ijk)) / 1000.0
    return apply(np.linalg.inv(np.asarray(to_scanner, dtype=float)), scanner)


def march(volume: Volume, to_tex: np.ndarray, origin, direction, *, level: Optional[float] = None,
          step: float = 0.0005, reach: float = 1.0) -> Optional[np.ndarray]:
    """Where a ray first meets the volume at ``level`` (the skin's by
    default): the point in the frame drawn, or None. A CPU march for
    picking (half a millimetre a step, refined to a twentieth)."""
    from scipy import ndimage

    level = volume.iso if level is None else level
    o = np.asarray(origin, dtype=float)
    d = np.asarray(direction, dtype=float)
    d = d / (np.linalg.norm(d) or 1.0)
    t = np.arange(0.0, reach, step)
    pts = o + t[:, None] * d
    tex = pts @ to_tex[:3, :3].T + to_tex[:3, 3]
    inside = np.all((tex >= 0.0) & (tex <= 1.0), axis=1)
    if not inside.any():
        return None
    size = np.asarray(volume.data.shape[:3], dtype=float)
    vox = tex * size - 0.5
    values = np.zeros(len(t))
    values[inside] = ndimage.map_coordinates(volume.data, vox[inside].T, order=1,
                                             mode="nearest") / 255.0
    hit = np.flatnonzero(inside & (values >= level))
    if not hit.size:
        return None
    k = int(hit[0])
    lo, hi = max(t[k] - step, 0.0), t[k]
    for _ in range(5):
        mid = (lo + hi) / 2.0
        p = o + mid * d
        v = ndimage.map_coordinates(volume.data, ((p @ to_tex[:3, :3].T + to_tex[:3, 3])
                                                  * size - 0.5)[:, None], order=1,
                                    mode="nearest")[0] / 255.0
        lo, hi = (lo, mid) if v >= level else (mid, hi)
    return o + hi * d


# -- landmarks ---------------------------------------------------------------------


def landmarks_from_sidecar(sidecar: Mapping, affine: np.ndarray) -> dict[str, np.ndarray]:
    """The T1w's fiducials from its sidecar's ``AnatomicalLandmarkCoordinates``
    (voxel indices, BIDS), in scanner space (metres). Names are matched as
    BIDS and MNE write them (``NAS``/``LPA``/``RPA``, and the long forms)."""
    aliases = {"NAS": ("NAS", "Nasion", "NASION", "nasion", "NZ"),
               "LPA": ("LPA", "LeftPreauricular", "lpa", "LeftPreAuricular"),
               "RPA": ("RPA", "RightPreauricular", "rpa", "RightPreAuricular")}
    table = sidecar.get("AnatomicalLandmarkCoordinates") if sidecar else None
    out: dict[str, np.ndarray] = {}
    if not isinstance(table, Mapping):
        return out
    for name, spellings in aliases.items():
        for spelling in spellings:
            value = table.get(spelling)
            if value is None:
                continue
            try:
                ijk = np.asarray(value, dtype=float).reshape(3)
            except (TypeError, ValueError):
                continue
            if np.all(np.isfinite(ijk)):
                out[name] = _world_mm(np.asarray(affine, dtype=float), ijk[None])[0] / 1000.0
                break
    return out


def landmarks_to_voxels(points: Mapping[str, np.ndarray], affine: np.ndarray
                        ) -> dict[str, list[float]]:
    """Scanner positions (metres) as the voxel indices BIDS records in
    ``AnatomicalLandmarkCoordinates`` (two decimals: a hundredth of a voxel)."""
    inverse = np.linalg.inv(np.asarray(affine, dtype=float))
    out = {}
    for name in FIDUCIALS:
        if name in points:
            mm = np.asarray(points[name], dtype=float) * 1000.0
            ijk = inverse[:3, :3] @ mm + inverse[:3, 3]
            out[name] = [round(float(v), 2) for v in ijk]
    return out


# -- transforms ----------------------------------------------------------------------


def apply(trans: np.ndarray, points) -> np.ndarray:
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return p @ trans[:3, :3].T + trans[:3, 3]


def fit_points(source, target, weights=None) -> np.ndarray:
    """The rigid transform moving ``source`` onto ``target`` (n, 3) in the
    weighted least-squares sense (Kabsch; no scaling, no reflection)."""
    src = np.asarray(source, dtype=float).reshape(-1, 3)
    dst = np.asarray(target, dtype=float).reshape(-1, 3)
    w = np.ones(len(src)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    mu_s, mu_d = w @ src, w @ dst
    cov = ((src - mu_s) * w[:, None]).T @ (dst - mu_d)
    u, _s, vt = np.linalg.svd(cov)
    flip = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    rotation = vt.T @ np.diag([1.0, 1.0, flip]) @ u.T
    trans = np.eye(4)
    trans[:3, :3] = rotation
    trans[:3, 3] = mu_d - rotation @ mu_s
    return trans


def fit_fiducials(head: Mapping[str, np.ndarray], mri: Mapping[str, np.ndarray],
                  weights: Mapping[str, float] = FIDUCIAL_WEIGHTS) -> Optional[np.ndarray]:
    """The transform putting the MEG fiducials (head frame) on the T1w's;
    None without the three in both."""
    names = [n for n in FIDUCIALS if n in head and n in mri]
    if len(names) < 3:
        return None
    return fit_points([head[n] for n in names], [mri[n] for n in names],
                      [weights.get(n, 1.0) for n in names])


def _rotation(omega: np.ndarray) -> np.ndarray:
    """The rotation of the small-angle vector ``omega`` (Rodrigues)."""
    angle = float(np.linalg.norm(omega))
    if angle < 1e-12:
        return np.eye(3)
    k = omega / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * (kx @ kx)


@dataclass(frozen=True)
class Fit:
    """A coregistration: the transform and how well it fits."""

    trans: np.ndarray
    #: Each head point's distance to the scalp (m), signed: outside positive.
    distances: np.ndarray
    #: Head points left out as too far from the scalp.
    outliers: np.ndarray
    iterations: int = 0

    @property
    def median_mm(self) -> float:
        d = np.abs(self.distances[~self.outliers]) if self.distances.size else np.zeros(0)
        return float(np.median(d) * 1000.0) if d.size else float("nan")

    @property
    def mean_mm(self) -> float:
        d = np.abs(self.distances[~self.outliers]) if self.distances.size else np.zeros(0)
        return float(np.mean(d) * 1000.0) if d.size else float("nan")

    @property
    def max_mm(self) -> float:
        d = np.abs(self.distances[~self.outliers]) if self.distances.size else np.zeros(0)
        return float(np.max(d) * 1000.0) if d.size else float("nan")


class _Surface:
    """A scalp to measure distances against: nearest vertex and its normal."""

    def __init__(self, scalp: Scalp) -> None:
        from scipy.spatial import cKDTree

        self.vertices = scalp.mesh.vertices
        self.normals = scalp.normals
        self.tree = cKDTree(self.vertices)

    def nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per point the nearest vertex, its normal, and the signed distance
        along it (point to plane: the mesh's spacing does not count)."""
        _d, idx = self.tree.query(points)
        q, n = self.vertices[idx], self.normals[idx]
        return q, n, np.einsum("ij,ij->i", points - q, n)


def distances(scalp: Scalp, points_head, trans: np.ndarray) -> np.ndarray:
    """Each head point's signed distance to the scalp under ``trans`` (m)."""
    return _Surface(scalp).nearest(apply(trans, points_head))[2]


def icp(scalp: Scalp, points_head, start: np.ndarray, *,
        fiducials: Optional[tuple[Mapping, Mapping]] = None,
        weights: Mapping[str, float] = FIDUCIAL_WEIGHTS, iterations: int = 50,
        outlier: float = OUTLIER_DISTANCE, translate_only: bool = False) -> Fit:
    """Rigid ICP of the digitised head points onto the scalp, point to
    plane, from ``start``; ``fiducials`` = (head, mri) pairs pulled
    together (point to point) with ``weights``. Points further than
    ``outlier`` from the scalp are left out of each step (and reported)."""
    surface = _Surface(scalp)
    points = np.asarray(points_head, dtype=float).reshape(-1, 3)
    trans = np.array(start, dtype=float)
    pairs = []
    if fiducials is not None:
        head, mri = fiducials
        pairs = [(np.asarray(head[n], float), np.asarray(mri[n], float), weights.get(n, 1.0))
                 for n in FIDUCIALS if n in head and n in mri]
    done = 0
    for done in range(1, iterations + 1):
        moved = apply(trans, points)
        q, n, d = surface.nearest(moved)
        keep = np.abs(d) <= max(outlier, 3.0 * float(np.median(np.abs(d))))
        rows = [np.c_[np.cross(moved[keep], n[keep]), n[keep]]]
        rhs = [-d[keep]]
        wts = [np.ones(int(keep.sum()))]
        for head_p, mri_p, w in pairs:
            p = apply(trans, head_p)[0]
            residual = p - mri_p
            # d(R p + t) = omega x p + t: the Jacobian of omega is -[p]x.
            jac = np.c_[-np.array([[0.0, -p[2], p[1]], [p[2], 0.0, -p[0]],
                                   [-p[1], p[0], 0.0]]), np.eye(3)]
            rows.append(jac)
            rhs.append(-residual)
            wts.append(np.full(3, w))
        a = np.vstack(rows)
        b = np.concatenate(rhs)
        w = np.sqrt(np.concatenate(wts))
        if translate_only:
            a = a[:, 3:]
        x, *_ = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)
        omega, shift = (np.zeros(3), x) if translate_only else (x[:3], x[3:])
        step = np.eye(4)
        step[:3, :3] = _rotation(omega)
        step[:3, 3] = shift
        trans = step @ trans
        if np.linalg.norm(omega) < 1e-5 and np.linalg.norm(shift) < 1e-5:
            break
    d = surface.nearest(apply(trans, points))[2]
    outliers = np.abs(d) > max(outlier, 3.0 * float(np.median(np.abs(d))))
    return Fit(trans, d, outliers, done)


def estimate(scalp: Scalp, points_head, head_fiducials: Optional[Mapping] = None) -> Fit:
    """The transform from the head shape alone (no MRI fiducials yet): the
    head frame and the scanner are both right-anterior-superior, so the
    starts are the head's top put on the scalp's top, turned up to 20
    degrees about each axis; ICP from each, the closest fit kept."""
    points = np.asarray(points_head, dtype=float).reshape(-1, 3)
    if head_fiducials:
        # The fiducials are on the skin too: as scalp points they hold the
        # fit a little against sliding over a round head (on MNE's sample,
        # 6.5 mm mean from MNE's transform instead of 7.0 mm).
        extra = np.asarray([head_fiducials[n] for n in FIDUCIALS if n in head_fiducials])
        cloud = np.vstack([points, extra]) if len(extra) else points
    else:
        cloud = points
    points = cloud
    # The head's top on the scalp's top: in the head frame the highest
    # point, on the scalp the highest vertex.
    top_head = cloud[np.argmax(cloud[:, 2])]
    top_scalp = scalp.mesh.vertices[np.argmax(scalp.mesh.vertices[:, 2])]
    best: Optional[Fit] = None
    for yaw in (-20.0, 0.0, 20.0):
        for pitch in (-20.0, 0.0, 20.0):
            for roll in (0.0,) if pitch or yaw else (-10.0, 0.0, 10.0):
                rot = (_rotation(np.radians([0.0, 0.0, yaw]))
                       @ _rotation(np.radians([pitch, 0.0, 0.0]))
                       @ _rotation(np.radians([0.0, roll, 0.0])))
                start = np.eye(4)
                start[:3, :3] = rot
                start[:3, 3] = top_scalp - rot @ top_head
                # Settle the position first, then everything.
                first = icp(scalp, points, start, iterations=15, translate_only=True)
                fit = icp(scalp, points, first.trans, iterations=60)
                if best is None or fit.median_mm < best.median_mm:
                    best = fit
    return best


def anatomical_landmarks(trans: np.ndarray, head_fiducials: Mapping[str, np.ndarray]
                         ) -> dict[str, np.ndarray]:
    """The MEG fiducials carried into the T1w (scanner, metres): what BIDS
    records as the T1w's landmarks for this transform."""
    return {n: apply(trans, head_fiducials[n])[0] for n in FIDUCIALS if n in head_fiducials}


# -- tools for the user (round 5) ------------------------------------------------

#: The face a defaced T1w lacks, in the head frame: the front of the head
#: (in front of the ears by this much, m) and below the nasion's level plus
#: this (m, for the eyebrows the defacing takes too).
FACE_FRONT = 0.02
FACE_ABOVE_NASION = 0.015


def face_points(points_head, landmarks: Optional[Mapping] = None) -> np.ndarray:
    """Which digitised head points lie on the face (a mask): in the front of
    the head and below the nasion's level (MNE's head frame: +y to the
    nose, +z up). A defaced T1w has no face for them to fit to, and pulled
    towards where it was they tip the head forwards."""
    p = np.asarray(points_head, dtype=float).reshape(-1, 3)
    nas = (landmarks or {}).get("NAS")
    level = float(nas[2]) if nas is not None else 0.0
    return (p[:, 1] > FACE_FRONT) & (p[:, 2] < level + FACE_ABOVE_NASION)


def rigid(translation_mm=(0.0, 0.0, 0.0), rotation_deg=(0.0, 0.0, 0.0),
          centre=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A rigid transform (metres): turned about ``centre`` by
    ``rotation_deg`` (about x, then y, then z: right, front, up), then
    moved by ``translation_mm``."""
    rx, ry, rz = np.radians(np.asarray(rotation_deg, dtype=float))
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), \
        np.sin(rz)
    turn = (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))
    c = np.asarray(centre, dtype=float)
    m = np.eye(4)
    m[:3, :3] = turn
    m[:3, 3] = c - turn @ c + np.asarray(translation_mm, dtype=float) / 1000.0
    return m


def rotation_degrees(turn: np.ndarray) -> tuple[float, float, float]:
    """The angles :func:`rigid` takes (about x, then y, then z, degrees)
    of a rotation matrix."""
    r = np.asarray(turn, dtype=float)[:3, :3]
    ry = float(np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))
    rx = float(np.arctan2(r[2, 1], r[2, 2]))
    rz = float(np.arctan2(r[1, 0], r[0, 0]))
    return float(np.degrees(rx)), float(np.degrees(ry)), float(np.degrees(rz))


def rigid_turned(translation_mm, rotation_deg, axis: int, angle: float
                 ) -> tuple[list[float], list[float]]:
    """:func:`rigid`'s numbers after a further turn of ``angle`` radians
    about the frame's ``axis`` through the moved centre (as a 3-D program's
    ring turns an object where it is): the move stays, the angles change."""
    from ..gizmo import rotation

    before = rigid((0.0, 0.0, 0.0), rotation_deg)[:3, :3]
    return [float(v) for v in translation_mm], \
        list(rotation_degrees(rotation(axis, angle) @ before))


#: Median distance of the head points to the scalp (mm): a fit within the
#: first is good, within the second worth a look, beyond it poor. MNE's
#: coregistration tutorial reads a few millimetres as good; a defaced or
#: thick-haired head adds some.
GOOD_MM, FAIR_MM = 3.0, 5.0


def verdict(fit: Optional["Fit"], gaps_mm: Optional[Mapping[str, float]] = None
            ) -> tuple[str, str]:
    """How good a fit is: ``good``, ``fair``, ``poor`` or ``""`` (nothing to
    judge), and why, in words."""
    gaps = {k: v for k, v in (gaps_mm or {}).items() if np.isfinite(v)}
    worst_gap = max(gaps.values()) if gaps else None
    if fit is None or not fit.distances.size or not np.isfinite(fit.median_mm):
        if worst_gap is None:
            return "", "Not fitted yet."
        level = "good" if worst_gap <= 5.0 else ("fair" if worst_gap <= 10.0 else "poor")
        return level, (f"Fitted to the landmarks alone: the furthest pair {worst_gap:.1f} mm "
                       "apart. Head points would measure it on the scalp.")
    median = fit.median_mm
    level = "good" if median <= GOOD_MM else ("fair" if median <= FAIR_MM else "poor")
    words = {"good": "Good", "fair": "Worth a look", "poor": "Poor"}[level]
    text = f"{words}: the head points lie {median:.1f} mm from the scalp (median)"
    if worst_gap is not None:
        text += f"; the landmarks within {worst_gap:.1f} mm of the T1w's"
    return level, text + "."


def bids_uri(root: Path, path: Path) -> str:
    """``bids::<path relative to the dataset>`` (POSIX)."""
    return "bids::" + Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


# -- the dataset ---------------------------------------------------------------------


def coordsystem_for(recording: Path) -> Optional[Path]:
    """The MEG/EEG recording's ``*_coordsystem.json`` beside it: the one
    whose entities all belong to the recording (the most specific first)."""
    from ..bids import parse_entities

    recording = Path(recording)
    mine = parse_entities(recording.name)
    best, best_n = None, -1
    try:
        candidates = sorted(recording.parent.glob("*_coordsystem.json"))
    except OSError:
        return None
    for path in candidates:
        theirs = parse_entities(path.name)
        if all(mine.get(k) == v for k, v in theirs.items()) and len(theirs) > best_n:
            best, best_n = path, len(theirs)
    return best


def _resolve(reference: str, root: Optional[Path], recording: Path) -> Optional[Path]:
    """A path as BIDS writes one in ``IntendedFor``: a ``bids::`` URI, or
    relative to the subject's folder."""
    if not isinstance(reference, str) or not reference:
        return None
    if reference.startswith("bids::"):
        return (Path(root) / reference[len("bids::"):]) if root is not None else None
    sub_dir = next((p for p in Path(recording).parents if p.name.startswith("sub-")), None)
    return sub_dir / reference if sub_dir is not None else None


def t1w_for(recording: Path, root: Optional[Path]) -> Optional[Path]:
    """The T1w to coregister ``recording`` with: the one its coordinate
    system names (``IntendedFor``), else the subject's T1w (the same
    session's first)."""
    import json

    from ..bids import anatomical_for, suffix_of

    coordsystem = coordsystem_for(recording)
    if coordsystem is not None:
        try:
            meta = json.loads(coordsystem.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        named = meta.get("IntendedFor")
        for ref in named if isinstance(named, list) else [named]:
            path = _resolve(ref, root, recording)
            if path is not None and path.is_file():
                return path
    found = anatomical_for(recording)
    return found if found is not None and suffix_of(found.name) == "T1w" else None


#: Coordinate systems (BIDS names) that ARE MNE's head frame: right,
#: anterior, superior, the origin between the preauricular points, the
#: nasion on +y.
HEAD_FRAME_SPACES = ("ElektaNeuromag", "CapTrak")
#: Coordinate systems MNE reaches from its head frame by the recording's
#: own transform (``info["ctf_head_t"]``): CTF's and 4D's frames (x to the
#: nasion, y to the left ear).
DEVICE_HEAD_SPACES = ("CTF", "4DBti")


def space_transform(t1w: Path, coordsystem: Optional[Mapping], info) -> Optional[np.ndarray]:
    """When the T1w is already in the recording's coordinate system (its
    ``space-<label>`` is the coordinate system file's MEG or EEG coordinate
    system, as MOUS's ``space-CTF_T1w`` is): the transform from the head
    frame to the T1w's scanner space (metres). None otherwise, or when the
    recording does not carry the transform its system needs."""
    from ..bids import parse_entities

    space = parse_entities(Path(t1w).name).get("space")
    if not space or not isinstance(coordsystem, Mapping):
        return None
    systems = {coordsystem.get("MEGCoordinateSystem"), coordsystem.get("EEGCoordinateSystem")}
    if space not in systems:
        return None
    if space in HEAD_FRAME_SPACES:
        return np.eye(4)
    if space in DEVICE_HEAD_SPACES:
        device = info.get("ctf_head_t") if info is not None else None
        if device is None:
            return None
        # MNE's transform goes from the device's frame to the head frame.
        return np.linalg.inv(np.asarray(device["trans"], dtype=float))
    return None


def recorded_placement(recording: Path, root: Optional[Path], info
                       ) -> tuple[Optional[Path], str, Optional[np.ndarray]]:
    """The T1w for ``recording`` and how its coregistration is recorded:
    ``(t1w, "landmarks", None)`` when the T1w's sidecar holds its fiducials,
    ``(t1w, "space", trans)`` when the T1w is already in the recording's
    coordinate system (``trans`` from the head frame to its space),
    ``(t1w, "", None)`` when nothing is recorded, ``(None, "", None)``
    without a T1w. Sidecar reads only."""
    import json

    from ..bids import sidecar_for

    t1w = t1w_for(Path(recording), root)
    if t1w is None:
        return None, "", None
    try:
        meta = json.loads(sidecar_for(t1w).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        meta = {}
    if isinstance(meta, Mapping) and meta.get("AnatomicalLandmarkCoordinates"):
        return t1w, "landmarks", None
    coordsystem = coordsystem_for(Path(recording))
    system = None
    if coordsystem is not None:
        try:
            system = json.loads(coordsystem.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            system = None
    trans = space_transform(t1w, system, info)
    if trans is not None:
        return t1w, "space", trans
    return t1w, "", None


def save_plan(root: Path, recording: Path, t1w: Path, trans: np.ndarray,
              head_fiducials: Mapping[str, np.ndarray], affine: np.ndarray
              ) -> list[tuple[Path, dict]]:
    """What saving a coregistration writes, as ``(path, json)`` pairs: the
    T1w sidecar's ``AnatomicalLandmarkCoordinates`` (the MEG fiducials
    carried into the T1w, in voxels), and the recording's coordinate
    system naming the T1w in ``IntendedFor`` (a BIDS URI, kept beside any
    it already names). Every other field of both files is kept."""
    import json

    from ..bids import sidecar_for

    def read(path: Path) -> dict:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    out = []
    sidecar = sidecar_for(Path(t1w))
    meta = read(sidecar)
    meta["AnatomicalLandmarkCoordinates"] = landmarks_to_voxels(
        anatomical_landmarks(trans, head_fiducials), affine)
    out.append((sidecar, meta))
    coordsystem = coordsystem_for(recording)
    if coordsystem is not None:
        meta = read(coordsystem)
        uri = bids_uri(root, t1w)
        named = meta.get("IntendedFor")
        if not named:
            meta["IntendedFor"] = uri
        elif isinstance(named, list):
            if uri not in named:
                meta["IntendedFor"] = [*named, uri]
        elif named != uri:
            meta["IntendedFor"] = [named, uri]
        out.append((coordsystem, meta))
    return out


__all__ = ["DEVICE_HEAD_SPACES", "FACE_ABOVE_NASION", "FACE_FRONT", "FAIR_MM", "FIDUCIALS",
           "FIDUCIAL_WEIGHTS", "Fit", "GOOD_MM", "HEAD_FRAME_SPACES", "face_points", "rigid",
           "rigid_turned", "rotation_degrees", "verdict",
           "OUTLIER_DISTANCE", "Scalp", "VOLUME_MAX", "recorded_placement", "space_transform",
           "Volume", "march", "prepare_volume", "texture_matrix", "volume_corners",
           "anatomical_landmarks", "apply", "bids_uri", "coordsystem_for", "distances",
           "estimate", "fit_fiducials", "fit_points", "head_mask", "icp",
           "landmarks_from_sidecar", "landmarks_to_voxels", "otsu", "read_image", "save_plan",
           "scalp_surface", "t1w_for"]
