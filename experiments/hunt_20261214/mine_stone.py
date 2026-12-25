"""Frozen BC with a two-level descent after the first cobblestone pickup."""
from mine_hybrid import Hybrid, main, np, math

def contrast(im):
    patch=im[25:39,25:39].astype(float).mean(-1)
    return float(patch.std()/max(1.,patch.mean()))

class Stone(Hybrid):
    stone_depth=None
    target_depth=None
    first_stone=None
    def plan_angles(self,depth,foot,step):
        # Never aim down through the floor in horizontal mode.
        if self.target_depth is not None and depth>=self.target_depth:
            return [5.,min(foot,36.)]
        return [5.,foot,step]

    def choose(self,im,s,t):
        if s['cobblestone'] and self.first_stone is None:self.first_stone=t
        if (self.first_stone is not None and self.stone_depth is None and
            t>=self.wait and abs(s['y']-round(s['y']))<=.025 and self.base is not None):
            self.stone_depth=self.base-round(s['y'])
            self.target_depth=self.stone_depth+2
        name,act,meta=super().choose(im,s,t)
        meta.update(stone_depth=self.stone_depth,target_depth=self.target_depth,
                    first_stone=self.first_stone,flat=self.angles is not None and len(self.angles)==2)
        if name=='chop' and self.hits==1:meta['contrast']=contrast(im)
        return name,act,meta

if __name__=='__main__':main(Stone,'mine_stone01')
