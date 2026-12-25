"""Optional RGB fallbacks for leaf screens and gray, vertically grained trunks."""
import numpy as np
from scipy.ndimage import find_objects, label


def leaf_center(frame):
    """After a confirmed leaf screen, examine only the next crosshair block."""
    r, g, b = frame[27:37, 27:37].astype(np.float32).transpose(2, 0, 1)
    leaf = (g > 1.28*r) & (g > 1.85*b) & (g < 120) & (g > 6)
    return leaf.mean() > .21 and (leaf | (np.maximum.reduce((r, g, b)) < 6)).mean() > .76


def leaf_screen(frame):
    r, g, b = frame[18:46, 18:46].astype(np.float32).transpose(2, 0, 1)
    leaf = (g > 1.30*r) & (g > 1.9*b) & (g < 120) & (g > 8)
    gap = (r < 6) & (g < 6) & (b < 6)
    screen = leaf | gap
    center = np.s_[9:19, 9:19]
    return (leaf.mean() > .36 and gap.mean() > .12 and screen.mean() > .78
            and screen[center].mean() > .95 and leaf[center].mean() > .25)


def gray_trunk(frame):
    r, g, b = frame.astype(np.float32).transpose(2, 0, 1)
    # Low-saturation bark, in contrast to neutral stone and warm brown dirt.
    bark = ((g > 20) & (g < 139) & (r > 1.03*g) & (r < 1.10*g)
            & (b > .86*g) & (b < .94*g))
    if bark[21:44].sum() < 50:
        return None
    leaves = (g > .86*r) & (g > 1.95*b) & (g < 96) & (g > 6)
    regions, _ = label(bark)
    candidates = []
    for index, (ys, xs) in enumerate(find_objects(regions), 1):
        width, height = xs.stop - xs.start, ys.stop - ys.start
        if width < 6 or height < 10 or ys.stop < 29 or ys.start > 37:
            continue
        body = regions[ys, xs] == index
        if body.mean() < .56:
            continue
        x = (xs.start + xs.stop - 1)/2
        if not 11 < x < 52:
            continue
        cover = leaves[max(0,ys.start-12):ys.start, max(0,xs.start-5):xs.stop+5]
        column = bark[26:38, 26:38].mean() > .9
        if not column and (not cover.size or cover.mean() < .28):
            continue
        # A solid close-up must still have vertical grain, not a flat wall.
        if column:
            patch = g[24:40,26:38]
            if np.abs(np.diff(patch,axis=1)).mean() <= 1.2 * max(.1,np.abs(np.diff(patch,axis=0)).mean()):
                continue
        y = max(ys.start+3, min(31.5,ys.stop-4))
        if not bark[int(y)-1:int(y)+2,int(x)-1:int(x)+2].mean() > .6:
            continue
        candidates.append(dict(x=x,y=y,width=width,height=height,cue='gray_trunk'))
    return max(candidates, key=lambda t:t['width']-abs(t['x']-31.5)*.2, default=None)
