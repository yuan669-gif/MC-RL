"""Conservative bark veto for the frozen cross-checked controller."""
import cv2,numpy as np,torch
from cross04 import CrossHunter,wolf
from hunt_probe import ROOT
from wood_close_signal import FrozenTrunkSignal,CHECKPOINT_SOURCE

WOOD=ROOT/CHECKPOINT_SOURCE

class BarkHunter(CrossHunter):
    def __init__(self,vision=None,legacy=None,wood=None):
        super().__init__(vision,legacy)
        self.wood=wood or FrozenTrunkSignal(WOOD)
        self.wood.model.requires_grad_(False)

    @torch.inference_mode()
    def detect(self,im):
        det=super().detect(im)
        if not det:return det
        low=cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)
        r,g,b=low.astype(np.int16).transpose(2,0,1)
        pale=(abs(r-g)<11)&(abs(g-b)<18)&(g>85)
        if pale.mean(0).max()<.60:return det
        trunk=self.wood._material_heat(low)>=0
        bark=pale&trunk
        out=[]
        for d in det:
            if not wolf(d) and min(d['w'],d['h'])>=12:
                x,y,u,v=np.array(d['box'])/2
                cols=slice(max(0,int(x)),int(u)+1)
                rows=slice(max(0,int(y)),int(v)+1)
                extent=bark[:,cols].mean(0)
                if (bark[rows,cols].mean()>=.50 and extent.mean()>=.40
                        and extent.max()>=.60 and trunk[rows,cols].mean()>=.80):
                    self.blocked.append(d['box'])
                    continue
            out.append(d)
        return out

    def choose(self,obs,t):
        self.blocked=[]
        row,m=super().choose(obs,t)
        row['bark_boxes']=self.blocked
        return row,m
