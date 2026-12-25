"""YOLO03 + water correction, with a local wolf veto, no area changes."""
from pathlib import Path
import sys
RUN=Path(__file__).resolve().parent/'native_128/yolo_03_hunt/20261218_01'
sys.path.insert(0,str(RUN/'src'))

def suspect(d):
    return d['w']*d['h']>=450 and (d['kind'] in ('chicken','sheep') or d['wolf']>.10 or d['crop_wolf']>.25)

def refine(im,det,old,strict=False):
    out=[]
    for d in det:
        if suspect(d):
            def same(w):
                return (abs(w['cx']-d['cx'])<=max(6,.4*d['w']) and
                        abs(w['cy']-d['cy'])<=max(6,.4*d['h']))
            alert=any(same(w) and ((w['wolf']>=.85 and max(d['crop_wolf'],w['crop_wolf'])>.15) or (w['wolf']>=.42 and w['crop_wolf']>.55))
                      for w in old)
            weak_bird=strict and d['kind']=='chicken' and (d['crop_wolf']>=.40 or d['score']<.55)
            if alert or d['crop_wolf']>=.60 or weak_bird:
                d=dict(d,wolf_raw=d['wolf'],wolf=1.,wolf_guard=True)
        out.append(d)
    return out

class VerifiedVision:
    def __init__(self):
        from yolo03_adapter import Yolo03Vision
        from active_hunt import Vision,digest
        file=RUN/'weights/yolo03.pt'
        assert digest(file)=='86559dcee1e6e838b5397b857294a72756d6c0e1a9f029f44d1ae8ebd1b6fc84'
        self.new=Yolo03Vision(file,use_water=True,penalty=.30)
        self.old=Vision()
    def __call__(self,im):
        det=self.new(im)
        return refine(im,det,self.old(im) if any(map(suspect,det)) else [],strict=True)
