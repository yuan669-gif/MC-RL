"""Estimate centered target depth from RGB magnification and standard camera pose."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


CENTER = 31.5  # 64 × 64 pixel centers are indexed from 0 to 63.
DEPTHS = np.linspace(2.0, 10.0, 401)
PATCHES = ((3, 5), (5, 7), (7, 9), (10, 12))


def camera_basis(pose):
    yaw, pitch = np.deg2rad([pose['yaw'], pose['pitch']])
    forward = np.array([-np.sin(yaw) * np.cos(pitch), -np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
    right = np.array([-np.cos(yaw), 0, -np.sin(yaw)])
    return np.column_stack((right, np.cross(forward, right), forward))


def rgb_samples(image, x, y):
    image = image.astype(np.float32, copy=False)
    return np.stack([map_coordinates(channel, (y + CENTER, x + CENTER), order=1)
                     for channel in image.transpose(2, 0, 1)], axis=-1)


def patch_grid(half_width, half_height):
    # Sample symmetrically between both views to avoid giving one frame the
    # sharpness advantage of sitting exactly on the integer pixel grid.
    return np.meshgrid(np.arange(-half_width, half_width + 0.25, 0.5),
                       np.arange(-half_height, half_height + 0.25, 0.5))


def focal_from_turn(turned_frame, turned_pose, frame, pose):
    """Estimate projection focal length from a fixed-position camera rotation."""
    choices = np.arange(8.0, 76.01, 0.5)[:, None, None]
    x, y = patch_grid(12, 12)
    rotation = camera_basis(pose).T @ camera_basis(turned_pose)
    rotated = rotation @ np.stack([x / choices, y / choices, np.ones_like(x / choices)], axis=-2)
    u = choices * rotated[:, :, 0] / rotated[:, :, 2]
    v = choices * rotated[:, :, 1] / rotated[:, :, 2]
    costs = np.abs(rgb_samples(frame, u, v) - rgb_samples(turned_frame, x, y)).mean(axis=(1, 2, 3))
    return float(choices[int(costs.argmin()), 0, 0])


def estimate_trunk_range(before, after, pose_before, pose_after, focal, patch):
    """Register only the central patch over front-plane distance hypotheses.

    For purely axial motion each hypothesis implies magnification 1 + dz / d,
    where d is post-move depth. Standard XYZ and camera angles account for
    small off-axis motion. No depth labels enter this function.
    """
    basis = camera_basis(pose_before)
    other_basis = camera_basis(pose_after)
    translation = np.array([pose_after[k] - pose_before[k] for k in ('x', 'y', 'z')])
    dx, dy, dz = basis.T @ translation
    if dz < 0.08 or np.linalg.norm(translation) > 1.0 or np.trace(basis.T @ other_basis) < 2.9999:
        return None

    half_width, half_height = patch
    x, y = patch_grid(half_width, half_height)
    depth = DEPTHS[:, None, None]
    z_mid = depth + dz / 2
    z_before = depth + dz
    # Project midpoint-plane texture coordinates back into both cameras.
    x_before = x * z_mid / z_before + focal * dx / (2 * z_before)
    y_before = y * z_mid / z_before + focal * dy / (2 * z_before)
    x_after = x * z_mid / depth - focal * dx / (2 * depth)
    y_after = y * z_mid / depth - focal * dy / (2 * depth)
    a = rgb_samples(before, x_before, y_before)
    b = rgb_samples(after, x_after, y_after)
    weights = np.exp(-0.5 * ((x / (half_width * .6)) ** 2 + (y / (half_height * .6)) ** 2))
    residual = a - b
    # Subtract patch-wide brightness drift, then limit the effect of pixels
    # whose depth differs from the trunk or whose appearance has changed.
    drifts = (weights[:, :, None] * residual).sum(axis=(1, 2), keepdims=True) / weights.sum()
    error = np.sqrt((residual - drifts) ** 2 + 4)
    cost = (weights * error.mean(axis=-1)).sum(axis=(1, 2)) / weights.sum()
    index = int(cost.argmin())
    distance = float(DEPTHS[index])
    return dict(distance=distance, scale=float(1 + dz / distance), axial_displacement=float(dz),
                min_cost=float(cost[index]), cost_at_cutoff=float(np.interp(4.5, DEPTHS, cost)),
                at_search_edge=index in (0, len(DEPTHS) - 1))


def estimate_from_local_expansion(before, after, pose_before, pose_after, patch):
    """Fit horizontal trunk expansion jointly with small image translations.

    Brightness differences around the two sides of the trunk constrain the
    change in width. A separate translation term absorbs small camera bob.
    """
    basis = camera_basis(pose_before)
    other = camera_basis(pose_after)
    translation = [pose_after[k] - pose_before[k] for k in ('x', 'y', 'z')]
    dz = float(basis[:, 2] @ translation)
    if dz < .08 or np.linalg.norm(translation) > 1 or np.trace(basis.T @ other) < 2.9999:
        return None

    width, height = patch
    x, y = np.meshgrid(np.arange(-width, width) + .5, np.arange(-height, height) + .5)
    a = gaussian_filter(before.astype(float), (.65, .65, 0))
    b = gaussian_filter(after.astype(float), (.65, .65, 0))
    avg = (a + b) / 2
    dy, dx = np.gradient(avg, axis=(0, 1))
    ix, iy = (x + CENTER).astype(int), (y + CENTER).astype(int)
    dx = dx[iy, ix]
    dy = dy[iy, ix]
    drift = np.broadcast_to(np.eye(3), (2 * height, 2 * width, 3, 3))
    design = np.concatenate([np.stack([-x[:, :, None] * dx, -dx, -dy], axis=-1), drift], axis=-1).reshape(-1, 6)
    change = (b - a)[iy, ix].ravel()
    spatial = np.repeat(np.exp(-.5 * ((x / (.65 * width)) ** 2 + (y / (.65 * height)) ** 2)).ravel(), 3)
    weights = np.sqrt(spatial)
    for _ in range(3):
        coefficients, _, rank, _ = np.linalg.lstsq(design * weights[:, None], change * weights, rcond=None)
        if rank < design.shape[1]:
            return None
        residual = design @ coefficients - change
        weights = np.sqrt(spatial / np.maximum(1, np.abs(residual) / 4))
    expansion = float(coefficients[0])
    if expansion <= 0:
        return dict(distance=None, scale=None, axial_displacement=dz,
                    width_expansion=expansion, at_search_edge=True)
    distance = dz * (1 / expansion - .5)
    return dict(distance=distance, scale=float((1 + expansion / 2) / (1 - expansion / 2)) if expansion < 2 else None,
                axial_displacement=dz, width_expansion=expansion,
                image_shift=coefficients[1:3].tolist(), at_search_edge=not DEPTHS[0] < distance < DEPTHS[-1])
