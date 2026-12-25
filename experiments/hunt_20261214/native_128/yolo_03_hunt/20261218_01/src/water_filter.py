"""Candidate-score water correction for YOLO 03 (diagnostic, independent of the controller).

The mask is deliberately simple and inspectable: blue water pixels are
B > 1.5*G, B > 1.6*R and B > 90 in floating RGB.  The risk focuses on the
candidate centre and the narrow surrounding ring, and is reduced when the
centre contains a sizeable non-blue silhouette.
"""
import numpy as np
import cv2


def blue_mask(rgb):
    a = np.asarray(rgb, dtype=np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (b > 1.5 * g) & (b > 1.6 * r) & (b > 90.0)


def _frac(mask):
    return float(mask.mean()) if mask.size else 0.0


def largest_cc_fraction(mask, window=None):
    m = np.asarray(mask, dtype=np.uint8)
    if window is not None:
        x, y, u, v = window
        m = m[y:v, x:u]
    if not m.any():
        return 0.0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max()) / float(m.size)


def box_water_features(rgb, box):
    """Features from a candidate's box, central region and surrounding ring."""
    h, w = np.asarray(rgb).shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return dict(full=0.0, center=0.0, ring=0.0, largest_cc=0.0,
                    center_nonblue_cc=0.0, center_nonblue=0.0)
    mask = blue_mask(rgb)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    iw, ih = (x2 - x1), (y2 - y1)
    cw, ch = max(2, int(round(iw * 0.5))), max(2, int(round(ih * 0.5)))
    cbox = (int(round(cx - cw / 2)), int(round(cy - ch / 2)),
            int(round(cx + cw / 2)), int(round(cy + ch / 2)))
    # Narrow ring: expand the box by ~1/6 of its larger side.
    pad = max(2, int(round(max(iw, ih) / 6.0)))
    ebox = (max(0, int(round(x1 - pad))), max(0, int(round(y1 - pad))),
            min(w, int(round(x2 + pad))), min(h, int(round(y2 + pad))))
    reg = mask[int(round(y1)):int(round(y2)), int(round(x1)):int(round(x2))]
    cbox_reg = mask[cbox[1]:cbox[3], cbox[0]:cbox[2]]
    e_reg = mask[ebox[1]:ebox[3], ebox[0]:ebox[2]]
    box_region = np.zeros_like(mask)
    box_region[int(round(y1)):int(round(y2)), int(round(x1)):int(round(x2))] = True
    ring_region = np.zeros_like(mask)
    ring_region[ebox[1]:ebox[3], ebox[0]:ebox[2]] = True
    ring_region &= ~box_region
    ring = _frac(mask[ring_region]) if ring_region.any() else 0.0
    return dict(full=_frac(reg), center=_frac(cbox_reg), ring=ring,
                largest_cc=largest_cc_fraction(mask, (int(round(x1)), int(round(y1)),
                                                       int(round(x2)), int(round(y2)))),
                center_nonblue_cc=largest_cc_fraction(~mask, cbox),
                center_nonblue=_frac(~cbox_reg))


def water_risk(rgb, box):
    """Return a [0,1] risk plus its inspectable components."""
    f = box_water_features(rgb, box)
    # Water in both the centre and the surrounding ring is the dangerous
    # artificial-'animal' pattern.  A sizeable non-blue central object reduces
    # the risk rather than triggering a one-vote veto.
    raw = f['center'] * (0.6 * f['full'] + 0.4 * f['ring'])
    protect = 1.0 - 0.45 * min(1.0, f['center_nonblue_cc'] * 2.0 + 0.25 * f['center_nonblue'])
    risk = float(np.clip(raw * protect, 0.0, 1.0))
    f['risk'] = risk
    return risk, f


def apply_filter(candidates, rgb, penalty, threshold=None):
    """Return copies with score_raw/water_risk/penalty/score_after.

    The original integrated score stays in ``score_raw``.  ``score_after`` is
    the value that a caller may rank on; this module never changes boxes,
    objectness, class/crop heads, tracking or attack rules.
    """
    out = []
    for d in candidates:
        risk, f = water_risk(rgb, d['box'])
        raw = float(d.get('score', 0.0))
        after = raw - float(penalty) * risk
        nd = dict(d)
        nd.update(score_raw=raw, water_risk=risk, water_features=f,
                  water_penalty=float(penalty), score_after=after, score=after)
        out.append(nd)
    return out
