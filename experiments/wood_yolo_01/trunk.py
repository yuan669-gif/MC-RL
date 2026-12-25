"""Single-class multi-scale trunk detector, HWC uint8 RGB in 128-space."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hunt_20261214'))
from tiny_yolo import TinyYolo,STRIDES,iou,torch,nn

class TrunkYOLO(TinyYolo):
    def __init__(self):
        super().__init__()
        # objectness is the sole class probability
        for head in (self.small,self.large):
            head[-1]=nn.Conv2d(head[-1].in_channels,5,1)
            nn.init.zeros_(head[-1].bias)
            with torch.no_grad():head[-1].bias[4]=-4.0

def decode(raw,s,grid):
    mid=(raw[...,:2].sigmoid()*2-.5+grid)*STRIDES[s]
    wh=(2*raw[...,2:4].sigmoid()).square()*raw.new_tensor(((10,19),(36,52))[s])
    return torch.cat([mid-wh/2,mid+wh/2],-1)

@torch.no_grad()
def predict(model,images,minimum=.1):
    all_boxes=[]
    for s,raw in enumerate(model(images)):
        b,h,w,_=raw.shape
        y,x=torch.meshgrid(torch.arange(h,device=raw.device),torch.arange(w,device=raw.device),indexing='ij')
        boxes=decode(raw,s,torch.stack([x,y],-1)).clamp(0,128)
        all_boxes.append(torch.cat((boxes,raw[...,4:].sigmoid()),-1).reshape(b,-1,5))
    out=[]
    for det in torch.cat(all_boxes,1):
        det=det[(det[:,4]>=minimum)&(det[:,2]>det[:,0]+2)&(det[:,3]>det[:,1]+4)]
        det=det[det[:,4].argsort(descending=True)[:80]]
        keep=[]
        while len(det) and len(keep)<20:
            best=det[0]
            keep.append(best)
            det=det[1:][iou(best[:4],det[1:,:4])<.4]
        out.append(torch.stack(keep).cpu() if keep else torch.empty((0,5)))
    return out
