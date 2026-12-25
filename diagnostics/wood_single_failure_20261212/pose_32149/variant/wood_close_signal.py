"""Coarse visual proximity cues for an already centered tree trunk."""

import numpy as np
import torch
from scipy.ndimage import binary_closing, find_objects, gaussian_filter, label

from spatial_wood_model import SpatialWoodModel
from wood_trunk_range import camera_basis, patch_grid, rgb_samples


CHECKPOINT_SOURCE = 'experiments/wood_spatial_boundary_20261211/center32/diagnostic.pt'


def center_run(mask):
    if not (mask[31] or mask[32]):
        return 0
    lo, hi = (31, 31) if mask[31] else (32, 32)
    while lo > 16 and mask[lo - 1]:
        lo -= 1
    while hi < 47 and mask[hi + 1]:
        hi += 1
    return hi - lo + 1


def shadowed_bark_width(frame):
    """Check an already centered, close trunk whose bark is in deep shade."""
    rgb = frame.astype(np.float32)
    red, green, blue = rgb.transpose(2, 0, 1)
    dark_brown = (red >= 8) & (red <= 80) & (red > 1.15 * green) & (green > 1.20 * blue)
    columns = dark_brown[17:47].mean(axis=0) >= .55
    width = center_run(columns)
    if width < 20 or not (columns[31] and columns[32]) or np.median(red[26:38, 26:38]) >= 52:
        return 0

    # Require overhead leaves and vertical grain to reject shaded dirt faces.
    upper_leaves = (green[:20] > 1.13 * red[:20]) & (green[:20] > 1.12 * blue[:20])
    bark = rgb[17:47, 24:40]
    across_grain = np.abs(np.diff(bark, axis=1)).mean()
    along_grain = np.abs(np.diff(bark, axis=0)).mean()
    if upper_leaves.mean() <= .22 or across_grain <= 1.7 * max(.1, along_grain):
        return 0
    return width


def oak_mask(rgb):
    red, green, blue = rgb.transpose(2, 0, 1)
    return ((red > 1.17 * green) & (red < 1.34 * green) & (blue < .654 * green)
            & (blue > .49 * green) & (red > 30) & (red < 172))


def oak_face_width(rgb, oak):
    """Measure centered oak independently of adjoining dirt and the image edges."""
    if oak[30:34, 30:34].mean() < .75:
        return 0
    columns = oak[18:46].mean(axis=0) > .5
    width = center_run(columns)
    if width < 20 or not columns[30:34].all():
        return 0
    center = rgb[18:46, 24:40]
    across = np.abs(np.diff(center, axis=1)).mean()
    along = np.abs(np.diff(center, axis=0)).mean()
    return width if across > 1.25 * max(.1, along) else 0


class FrozenTrunkSignal:
    def __init__(self, checkpoint):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model = SpatialWoodModel(reach_view='center32').eval()
        self.model.load_state_dict(saved['state_dict'])

    @torch.inference_mode()
    def confirm(self, image):
        """Use two exposure adjustments only for dim, ambiguous center crops."""
        frame = np.asarray(image)
        logit = self._material_heat(frame)[31:33, 31:33].mean().item()
        decision = dict(confirmed=logit >= 0, logit=logit, mode='raw_rgb')
        if logit >= 0 or logit < -.02 or frame[28:36, 28:36].mean() >= 64:
            return decision
        enhanced = [np.rint(255 * (frame / 255) ** gamma).astype(np.uint8) for gamma in (.8, .65)]
        scores = [self._material_heat(view)[31:33, 31:33].mean().item() for view in enhanced]
        return dict(confirmed=min(scores) >= 0, logit=logit, mode='shadow_compensation', adjusted_scores=scores)

    def _material_heat(self, frame):
        return self.model(torch.from_numpy(frame.copy())[None])['material_heatmap_logits'][0, 0].numpy()

    @staticmethod
    def canopy_x(frame, expected_x=31.5):
        """Find a distant crown silhouetted against sky, for steering only."""
        red, green, blue = frame.astype(np.float32).transpose(2, 0, 1)
        leaves = (green > 1.18 * red) & (green > 2.6 * blue) & (green <= 68) & (green > 7)
        sky = (blue > 1.18 * red) & (blue > 1.06 * green) & (blue >= 105)
        regions, _ = label(leaves, np.ones((3, 3)))
        candidates = []
        for index, (ys, xs) in enumerate(find_objects(regions), 1):
            width, height = xs.stop - xs.start, ys.stop - ys.start
            if not (6 <= width <= 46 and 4 <= height <= 34 and 2 <= ys.start <= 30 and 18 <= ys.stop <= 43):
                continue
            if xs.start < 2 or xs.stop > 62:
                continue
            body = regions[ys, xs] == index
            if body.mean() < .4 or body.sum() < 26:
                continue
            # Open sky on both sides separates isolated crowns from grassy hills.
            upper = slice(ys.start, ys.start + height // 2 + 1)
            left = sky[upper, max(0, xs.start - 4):xs.start]
            right = sky[upper, xs.stop:xs.stop + 4]
            above = sky[max(0, ys.start - 6):ys.start, xs]
            if above.mean() >= .53 and min(left.mean(), right.mean()) >= .4:
                x = (xs.start + xs.stop - 1) / 2
                candidates.append((abs(x - expected_x), x))
        return min(candidates)[1] if candidates else None

    @staticmethod
    def leaves_block_view(frame):
        red, green, blue = frame.astype(np.float32).transpose(2, 0, 1)
        # Sunlit leaf faces contain bright green patches and black gaps.
        leaves = (green > 1.18 * red) & (green > 2.6 * blue) & (green <= 125) & (green > 6)
        return (leaves[18:46, 18:46].mean() > .55 and leaves[29:35, 29:35].mean() > .4
                and leaves[44:56, 24:40].mean() > .4)

    @torch.inference_mode()
    def first_target(self, image, close_range=False):
        """Find a nearby trunk-shaped region, including off-center bark."""
        frame = np.asarray(image)
        rgb = frame.astype(np.float32)
        red, green, blue = rgb.transpose(2, 0, 1)
        foliage = (green > 1.07 * red) & (green > 1.12 * blue)
        pale = (rgb.mean(axis=-1) > 85) & (np.ptp(rgb, axis=-1) < 25)
        brown = (red > 1.1 * green) & (green > 1.12 * blue) & (red > 38) & (red < 215)
        heat = self._material_heat(frame)
        if close_range:
            dark_bark = (red > 1.09 * green) & (green > 1.1 * blue) & (red >= 22) & (red < 185)
            near = self._near_face((pale, dark_bark), heat)
            if near is not None:
                return near
            shadow_width = shadowed_bark_width(frame)
            if shadow_width:
                material = float(np.median(heat[26:38, 26:38]))
                return dict(x=31.5, y=31.5, width=float(shadow_width), height=30, material=material,
                            cue='shadowed_bark')
            oak = oak_mask(rgb)
            oak_width = oak_face_width(rgb, oak)
            if oak_width:
                return dict(x=31.5, y=31.5, width=float(oak_width), height=28,
                            material=float(np.median(heat[26:38, 26:38])), cue='oak_face')
        candidates = []
        for mask, limit in ((pale, .045), (brown, .025)):
            closed = binary_closing(mask, structure=np.ones((3, 1)))
            regions, _ = label(closed, structure=np.ones((3, 3)))
            for index, (ys, xs) in enumerate(find_objects(regions), 1):
                height, width = ys.stop - ys.start, xs.stop - xs.start
                x, y = (xs.start + xs.stop - 1) / 2, (ys.start + ys.stop - 1) / 2
                if not (3 <= width <= 24 and height >= max(5, width) and 10 < x < 54 and 12 < ys.start < 48):
                    continue
                region = regions[ys, xs] == index
                if region.mean() < .45:
                    continue
                inset = height // 4
                middle = slice(ys.start + inset, ys.stop - inset)
                body = regions[middle, xs] == index
                material = float(np.median(heat[middle, xs][body]))
                leaves = foliage[max(0, ys.start - 10):ys.start + 1,
                                 max(0, xs.start - 2):min(64, xs.stop + 2)]
                canopy = float(leaves.mean())
                if material < limit or (canopy < .15 and (width < 8 or height < 2 * width)):
                    continue
                row_width = float(np.median(body.sum(axis=1)))
                if row_width < 3:
                    continue
                priority = material + .05 * canopy + .003 * min(height, 18) - .003 * abs(x - 31.5)
                candidates.append((priority, dict(x=x, y=y, width=row_width, height=height,
                                                  material=material, canopy=canopy)))
        if candidates:
            return max(candidates, key=lambda item: item[0])[1]

        # At close range a dark trunk can extend beyond both image edges.
        # Require a narrow, continuous upright band to distinguish it from a slope.
        dark_bark = (red > 1.1 * green) & (green > 1.12 * blue) & (red > 25) & (red < 150)
        clipped, _ = label(binary_closing(dark_bark, structure=np.ones((3, 1))), structure=np.ones((3, 3)))
        nearby = []
        for index, (ys, xs) in enumerate(find_objects(clipped), 1):
            width = xs.stop - xs.start
            region = clipped[ys, xs] == index
            if ys.start > 5 or ys.stop < 58 or not 9 <= width <= 25 or region.mean() < .55:
                continue
            x = (xs.start + xs.stop - 1) / 2
            if not 12 < x < 52:
                continue
            if xs.start + 3 <= 31.5 <= xs.stop - 4:
                x = 31.5
            material = float(np.median(heat[ys, xs][region]))
            nearby.append(dict(x=x, y=31.5, width=float(width), height=ys.stop - ys.start,
                               material=material, standoff=max(.9, 14. / width)))
        if nearby:
            return min(nearby, key=lambda target: abs(target['x'] - 31.5))
        if close_range:
            # A brown slope can merge with bark in the broad color mask.
            # Use the narrower mask only for approach, never to authorize a cut.
            leaves = (green > 1.18 * red) & (green > 2.6 * blue) & (green <= 125) & (green > 6)
            if leaves[:20].mean() >= .3:
                narrow = self._near_face((oak,), heat)
                if narrow is not None and narrow['width'] < 20:
                    return dict(narrow, cue='oak_approach')
        return None

    @staticmethod
    def _near_face(masks, heat):
        """Retain a tall bark strip as the top and bottom leave the picture."""
        candidates = []
        for mask in masks:
            closed = binary_closing(mask, structure=np.ones((3, 3)))
            regions, _ = label(closed, structure=np.ones((3, 3)))
            for index, (ys, xs) in enumerate(find_objects(regions), 1):
                width, height = xs.stop - xs.start, ys.stop - ys.start
                if not (13 <= width <= 53 and height >= 29 and ys.start <= 27 and ys.stop >= 37):
                    continue
                if xs.start <= 1 or xs.stop >= 63:
                    continue
                region = regions[ys, xs] == index
                center_rows = regions[27:37, xs] == index
                if region.mean() < .48 or center_rows.mean() < .6:
                    continue
                x = (xs.start + xs.stop - 1) / 2
                if xs.start + 3 <= 31.5 <= xs.stop - 4 and (regions[30:34, 30:34] == index).mean() >= .55:
                    x = 31.5
                if abs(x - 31.5) > 10:
                    continue
                material = float(np.median(heat[ys, xs][region]))
                candidates.append(dict(x=x, y=31.5, width=float(width), height=height, material=material,
                                       standoff=14. / width))
        return min(candidates, key=lambda target: (abs(target['x'] - 31.5), -target['material'])) if candidates else None

    @torch.inference_mode()
    def measure(self, image):
        frame = np.asarray(image)
        if frame.shape != (64, 64, 3):
            raise ValueError('The frozen trunk signal expects 64 × 64 RGB.')
        heat = self._material_heat(frame)
        color = frame[27:37].astype(np.int16)
        reference = color[:, 31:33].mean(axis=1, keepdims=True)
        difference = np.abs(color - reference).mean(axis=-1)
        cues = {'material': float(heat[31:33, 31:33].mean())}
        for threshold in (18, 28, 40):
            width = [center_run(row < threshold) for row in difference]
            cues[f'color_width_{threshold}'] = float(np.median(width))
        for level in (0.0, 0.10, 0.20):
            width = [center_run(row >= level) for row in heat[27:37]]
            cues[f'material_width_{level:.2f}'] = float(np.median(width))
        return cues


def lateral_depth(before, after, start, finish, focal):
    """Track the centered patch sideways; inputs are RGB and ordinary pose."""
    b0, b1 = camera_basis(start), camera_basis(finish)
    xyz = lambda state: np.array([state[key] for key in ('x', 'y', 'z')])
    displacement = b1.T @ (xyz(finish) - xyz(start))
    yaw_motion = np.trace(b1.T @ b0)
    if abs(displacement[0]) < .45 or abs(displacement[2]) > .25 or yaw_motion < 2.9999:
        return None

    depths = np.linspace(1.5, 8.5, 141)
    smooth = [gaussian_filter(frame.astype(np.float32), (.55, .55, 0)) for frame in (before, after)]
    estimates = []
    for width, height in ((3, 5), (5, 7)):
        x, y = patch_grid(width, height)
        rays = np.stack((x / focal, y / focal, np.ones_like(x)), axis=-1)
        points = depths[:, None, None, None] * (rays @ (b0.T @ b1)) - displacement
        px = focal * points[..., 0] / points[..., 2]
        py = focal * points[..., 1] / points[..., 2]
        reference = rgb_samples(smooth[0], x, y)
        difference = rgb_samples(smooth[1], px, py) - reference
        weights = np.exp(-.5 * ((x / (width * .6)) ** 2 + (y / (height * .6)) ** 2))
        drift = (weights[..., None] * difference).sum(axis=(1, 2), keepdims=True) / weights.sum()
        cost = (weights * np.sqrt((difference - drift) ** 2 + 9).mean(axis=-1)).sum(axis=(1, 2)) / weights.sum()
        best = int(cost.argmin())
        if not 0 < best < len(depths) - 1:
            return None
        estimates.append(float(depths[best]))
    if abs(estimates[0] - estimates[1]) > 1.25:
        return None
    return dict(distance=float(np.mean(estimates)), patches=estimates, lateral_displacement=float(displacement[0]))
