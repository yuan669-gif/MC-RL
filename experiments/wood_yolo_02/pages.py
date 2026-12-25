"""Reproducible contact sheets of native 128px observations for trunk annotation."""
from pathlib import Path
import numpy as np
from PIL import Image
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent/'wood_yolo_01'
H = HERE.parent/'hunt_20261214/native_128'
sys.path.insert(0, str(OLD))
from samples import draw


def pages():
    for code, pattern, count in [
        ('w','yolo_03_hunt/*/data/new/*.npz',12),
        ('n','hunt_crop_01/*/pairs.npz',16),
        ('b','yolo_02_prep/local_yolo02_bg/*.npz',16),
        ('h','hunt04/hard_v1/*/empty.npz',24)]:
        rows = []
        for path in sorted(H.glob(pattern)):
            seed = int(path.stem if path.stem.isdigit() else path.parent.name)
            with np.load(path) as data:
                if code=='h':
                    split = {9940:'train',9941:'train',9942:'val',9943:'test'}[seed]
                    rgb = data['frames']
                else:
                    rgb = data['pov']
                    if 'frame_map' in data:
                        assert set(map(int,data['frame_map']))=={seed}
                    splits = set(map(str,np.atleast_1d(data['frame_split'] if 'frame_split' in data else data['split'])))
                    assert len(splits)==1
                    split = dict(train='train',cal='val',test='test')[splits.pop()]
            assert rgb.shape[1:]==(128,128,3)
            for i in np.linspace(1,len(rgb)-2,count).astype(int):
                meta=dict(seed=seed,frame=int(i),source=path.relative_to(ROOT).as_posix(),
                          split=split,width=128)
                rows.append((rgb[i],(seed,meta)))
        for i in range(0,len(rows),48):
            yield code+str(i//48), rows[i:i+48]
    rows=[]
    for p in sorted((ROOT/'diagnostics').glob('wood_pairs*/*/frames.npz')):
        seed=int(p.parent.name)
        split='test' if seed in (33423,33561) else 'val' if seed in (33412,33424) else 'train'
        with np.load(p) as data:
            rgb=data['pov']
        for i in np.linspace(3,len(rgb)-4,8).astype(int):
            meta=dict(seed=seed,frame=int(i),source=p.relative_to(ROOT).as_posix(),
                      split=split,width=64)
            f=np.array(Image.fromarray(rgb[i]).resize((128,128),Image.Resampling.BILINEAR))
            rows.append((f,(seed,meta)))
    for i in range(0,len(rows),48):
        yield 'p'+str(i//48),rows[i:i+48]


if __name__ == '__main__':
    index={}
    for name,rows in pages():
        print(name,len(rows))
        draw(rows, str(HERE/name))
        for j,(_,(_,meta)) in enumerate(rows):
            index[name+'_'+str(j)]=meta
    (HERE/'index.json').write_text(json.dumps(index,indent=1))
