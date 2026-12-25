"""Projection of teacher-known log blocks into the native 128px camera frame.

The detector itself never consumes the privileged grid.  The grid is used only
while preparing training labels; labels are exact vertices of visible log
blocks rather than human guesses.
"""
import math

import numpy as np

from .config import EYE_HEIGHT, FOV_DEGREES, GRID_MAX, GRID_MIN, GRID_SHAPE, IMAGE_SIZE

# mc_rl.privileged code values: 1=air, 2=log/log2, 3=leaves, 7/8=water/lava.
TRANSPARENT_CODES = {1, 7, 8}
OPAQUE_CODES = set(range(0, 17)) - TRANSPARENT_CODES


def normalize_grid(grid):
    return np.asarray(grid, dtype=np.uint8).reshape((GRID_SHAPE[1], GRID_SHAPE[2], GRID_SHAPE[0]))


def logs_from_grid(grid):
    """Return [(axis_y, axis_z, axis_x, cx, cy, cz), ...] in native-grid coords."""
    g = normalize_grid(grid)
    ys, zs, xs = np.where(g == 2)
    out = []
    for y, z, x in zip(ys, zs, xs):
        cx = float(x + GRID_MIN[0] + .5)
        cy = float(y + GRID_MIN[1] + .5)
        cz = float(z + GRID_MIN[2] + .5)
        out.append((int(y), int(z), int(x), cx, cy, cz))
    return out


def grid_offset_from_location(loc):
    px = float(np.asarray(loc['xpos']).reshape(-1)[0])
    py = float(np.asarray(loc['ypos']).reshape(-1)[0])
    pz = float(np.asarray(loc['zpos']).reshape(-1)[0])
    offset = np.array([np.floor(px) - px, np.floor(py) - py, np.floor(pz) - pz], dtype=float)
    return offset, (px, py, pz)


def relative_logs(grid, grid_offset):
    """Log block centers relative to the player's feet and native cell indices."""
    g = normalize_grid(grid)
    ys, zs, xs = np.where(g == 2)
    out = []
    for y, z, x in zip(ys, zs, xs):
        cx = x + GRID_MIN[0] + .5 + grid_offset[0]
        cy = y + GRID_MIN[1] + .5 + grid_offset[1]
        cz = z + GRID_MIN[2] + .5 + grid_offset[2]
        out.append((int(y), int(z), int(x), float(cx), float(cy), float(cz)))
    return out


def camera_basis(yaw_deg, pitch_deg):
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(pitch_deg))
    # Minecraft: yaw 0 looks +Z, yaw 90 looks -X; positive pitch looks down.
    f = np.array([-math.sin(yaw) * math.cos(pitch), -math.sin(pitch),
                  math.cos(yaw) * math.cos(pitch)], dtype=float)
    r = np.array([-math.cos(yaw), 0.0, -math.sin(yaw)], dtype=float)
    u = np.cross(r, f)
    return r, u, f


def project_point(p, yaw_deg, pitch_deg, image_size=IMAGE_SIZE, fov=FOV_DEGREES, eye=EYE_HEIGHT):
    r, u, f = camera_basis(yaw_deg, pitch_deg)
    q = np.array([p[0], p[1] - eye, p[2]], dtype=float)
    z = float(np.dot(q, f))
    if z <= 0.05:
        return None
    x = float(np.dot(q, r))
    y = float(np.dot(q, u))
    t = math.tan(math.radians(fov) / 2.0)
    cx = image_size / 2.0 + image_size / 2.0 * x / (z * t)
    cy = image_size / 2.0 - image_size / 2.0 * y / (z * t)
    return (cx, cy)


def _cell_index(q, offset):
    # grid cell centers are (index + GRID_MIN + .5 + offset)
    x = int(math.floor(q[0] - offset[0] - GRID_MIN[0]))
    y = int(math.floor(q[1] - offset[1] - GRID_MIN[1]))
    z = int(math.floor(q[2] - offset[2] - GRID_MIN[2]))
    return x, y, z


def _occupied(g, q, offset, target=None):
    ix, iy, iz = _cell_index(q, offset)
    if not (0 <= ix < GRID_SHAPE[0] and 0 <= iy < GRID_SHAPE[1] and 0 <= iz < GRID_SHAPE[2]):
        return False
    if target is not None and (ix, iy, iz) == target:
        return False
    return int(g[iy, iz, ix]) in OPAQUE_CODES


def _face_visible(face_point, normal, eye, target, g, offset):
    # Face normal must serve the camera side.
    if float(np.dot(normal, eye - np.asarray(face_point, dtype=float))) <= 0.0:
        return False
    length = float(np.linalg.norm(np.asarray(face_point) - eye))
    step = 0.08
    n = max(1, int(math.ceil(length / step)))
    for j in range(1, n):
        t = j / n
        q = eye + (np.asarray(face_point) - eye) * t
        if _occupied(g, q, offset, target=target):
            return False
    return True


def visible_logs(grid, grid_offset, yaw, pitch, image_size=IMAGE_SIZE, fov=FOV_DEGREES):
    """Return only log cells that have at least one camera-facing, unoccluded face.

    This is still a teacher label; it prevents labeling a trunk that is fully
    hidden behind leaves or terrain.  Small visible blocks are not discarded.
    """
    g = normalize_grid(grid)
    eye = np.array([0.0, EYE_HEIGHT, 0.0])
    out = []
    for (iy, iz, ix, cx, cy, cz) in relative_logs(grid, grid_offset):
        target = (ix, iy, iz)
        faces = (
            ((cx - .5, cy, cz), np.array([-1., 0., 0.])),
            ((cx + .5, cy, cz), np.array([1., 0., 0.])),
            ((cx, cy - .5, cz), np.array([0., -1., 0.])),
            ((cx, cy + .5, cz), np.array([0., 1., 0.])),
            ((cx, cy, cz - .5), np.array([0., 0., -1.])),
            ((cx, cy, cz + .5), np.array([0., 0., 1.])),
        )
        visible = False
        for face, normal in faces:
            if _face_visible(face, normal, eye, target, g, grid_offset):
                visible = True
                break
        if not visible:
            continue
        # Project the whole block.  Its back faces may be visible only when
        # the block is at the image edge; the bounding-box union is unchanged
        # for the ordinary camera-facing case.
        pts = []
        for dx in (-.5, .5):
            for dy in (-.5, .5):
                for dz in (-.5, .5):
                    q = project_point((cx + dx, cy + dy, cz + dz), yaw, pitch,
                                      image_size=image_size, fov=fov)
                    if q is not None:
                        pts.append(q)
        if not pts:
            continue
        xs = [q[0] for q in pts]
        ys = [q[1] for q in pts]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        if x2 < 0 or y2 < 0 or x1 >= image_size or y1 >= image_size:
            continue
        out.append(dict(cell=(ix, iy, iz), box=(x1, y1, x2, y2), rel=(cx, cy, cz)))
    return out


def trunk_boxes(grid, grid_offset, yaw, pitch, image_size=IMAGE_SIZE, fov=FOV_DEGREES):
    """Visible vertical log stacks -> one trunk box per stack.

    Adjacent 2x2 trunk columns with substantial vertical overlap are merged.
    A lone side log is kept as its own small wooden component; in practice the
    Minecraft 1.11 terrain trees in the collection set are 1x1 trunks.
    """
    visible = visible_logs(grid, grid_offset, yaw, pitch, image_size=image_size, fov=fov)
    stacks = {}
    for item in visible:
        ix, iy, iz = item['cell']
        stacks.setdefault((ix, iz), []).append(item)
    comps = []
    for (ix, iz), items in stacks.items():
        ys = [it['cell'][1] for it in items]
        comps.append(dict(cols={(ix, iz)}, yrange=(min(ys), max(ys)), items=list(items)))
    # Merge only adjacent columns with at least a 2-block vertical overlap.
    changed = True
    while changed:
        changed = False
        for a in range(len(comps)):
            if changed:
                break
            for b in range(a + 1, len(comps)):
                ca, cb = comps[a], comps[b]
                near = any(abs(xa - xb) <= 1 and abs(za - zb) <= 1
                           for xa, za in ca['cols'] for xb, zb in cb['cols'])
                if not near:
                    continue
                ylo = max(ca['yrange'][0], cb['yrange'][0])
                yhi = min(ca['yrange'][1], cb['yrange'][1])
                if yhi - ylo >= 2:
                    ca['cols'] |= cb['cols']
                    ca['yrange'] = (min(ca['yrange'][0], cb['yrange'][0]),
                                    max(ca['yrange'][1], cb['yrange'][1]))
                    ca['items'] = ca['items'] + cb['items']
                    comps.pop(b)
                    changed = True
                    break
    out = []
    for comp in comps:
        xs = [it['box'][0] for it in comp['items']] + [it['box'][2] for it in comp['items']]
        ys = [it['box'][1] for it in comp['items']] + [it['box'][3] for it in comp['items']]
        x1, y1, x2, y2 = max(0.0, min(xs)), max(0.0, min(ys)), min(float(image_size), max(xs)), min(float(image_size), max(ys))
        if x2 - x1 < .5 or y2 - y1 < .5:
            continue
        out.append(dict(kind='trunk', xyxy=[float(x1), float(y1), float(x2), float(y2)],
                        columns=sorted(comp['cols']), yrange=comp['yrange'],
                        visible_blocks=len(comp['items'])))
    out.sort(key=lambda d: (d['xyxy'][0], d['xyxy'][1]))
    return out


def mask_to_xyxy(mask):
    """ys, xs = np.where(mask); box = [xs.min(), ys.min(), xs.max()+1, ys.max()+1]."""
    ys, xs = np.where(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def mirror_xyxy(box, width):
    x1, y1, x2, y2 = box
    return [width - x2, y1, width - x1, y2]


def make_annotation(objects):
    return [dict(kind=o['kind'], xyxy=[int(round(v)) for v in o['xyxy']]) for o in objects]
