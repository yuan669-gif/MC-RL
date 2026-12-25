"""Small CPU classifier for a trunk face filling the crosshair region."""
from pathlib import Path
import numpy as np


def features(patches):
    # A 32 x 32 crop in the policy's 64 x 64 RGB view. Keep directional
    # gradients separate: bark grain, birch bands and soil have different axes.
    a = np.asarray(patches, dtype=np.float32)
    assert a.ndim == 4 and a.shape[1:] == (32, 32, 3)
    feats = []
    for half in (5, 10, 16):
        x = a[:,16-half:16+half,16-half:16+half]
        r,g,b = x.transpose(3,0,1,2)
        level = x.mean(3)
        for band in (level, (r-g)/(r+g+3), (g-b)/(g+b+3), np.ptp(x, axis=3)/(level+3)):
            feats += [band.mean((1,2)), band.std((1,2))]
        for mask in ((g>r*1.08)&(g>b*1.15), (r>g*1.09)&(g>b*1.17),
                     (r>g*1.32)&(g>b*1.27), (np.ptp(x,axis=3)<20)&(r>75), level<35):
            feats += [mask.mean((1,2)), mask.mean(1).std(1), mask.mean(2).std(1)]
        for step in (1,3):
            ax = np.abs(level[:,:,step:]-level[:,:,:-step])
            ay = np.abs(level[:,step:]-level[:,:-step])
            dx,dy = ax.mean((1,2)),ay.mean((1,2))
            feats += [(dx-dy)/(dx+dy+1), dx, dy, ax.mean(1).std(1), ay.mean(2).std(1)]
    return np.stack(feats, axis=1).astype('f')


class NearWood:
    def __init__(self, path):
        with np.load(Path(path),allow_pickle=False) as d:
            self.idx, self.cut, self.left, self.right, self.value = (
                d[k] for k in ('idx','cut','left','right','value'))
            self.threshold = float(d['threshold'])
            self.depth = int(d['depth'])

    def score(self, x):
        tree = np.arange(len(self.idx))[None,:]
        row = np.arange(len(x))[:,None]
        node = np.zeros((len(x),len(self.idx)), dtype=np.int32)
        for _ in range(self.depth):
            f = self.idx[tree,node]
            go_left = x[row,f] <= self.cut[tree,node]
            node = np.where(go_left, self.left[tree,node], self.right[tree,node])
        return self.value[tree,node].mean(1)

    def center(self, frame):
        return float(self.score(features(frame[None,16:48,16:48]))[0])
