"""Standalone YOLO-style RGB detector. No MineRL or training dependencies on import."""
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ('cow','pig','sheep','wolf','other')
STRIDES = (4,8)
ANCHORS = (10.,32.)


def conv(c,d,k=3,s=1):
    return nn.Sequential(nn.Conv2d(c,d,k,s,k//2,bias=False),nn.BatchNorm2d(d),nn.SiLU())


class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.layers = nn.Sequential(conv(c,c//2,1),conv(c//2,c))

    def forward(self,x):
        return x+self.layers(x)


def head(c):
    layer = nn.Conv2d(c,5+len(CLASSES),1)
    with torch.no_grad():
        layer.bias.zero_()
        layer.bias[4] = -4
    return nn.Sequential(conv(c,c),layer)


class TinyYolo(nn.Module):
    def __init__(self):
        super().__init__()
        self.shallow = nn.Sequential(conv(3,16,3,2),conv(16,32,3,2),Residual(32))
        self.middle = nn.Sequential(conv(32,48,3,2),Residual(48),Residual(48))
        self.deep = nn.Sequential(conv(48,80,3,2),Residual(80),conv(80,32,1))
        self.merge8 = conv(80,64)
        self.up = conv(64,24,1)
        self.merge4 = conv(56,40)
        self.small,self.large = head(40),head(64)

    def forward(self,rgb):
        # B,H,W,3 uint8. Pixel coordinates throughout are native 128-space.
        x = rgb.permute(0,3,1,2).float()/127.5-1
        a = self.shallow(x)
        b = self.middle(a)
        c = F.interpolate(self.deep(b),scale_factor=2,mode='nearest')
        mid = self.merge8(torch.cat([b,c],1))
        hi = self.merge4(torch.cat([a,F.interpolate(self.up(mid),scale_factor=2,mode='nearest')],1))
        return (self.small(hi).permute(0,2,3,1), self.large(mid).permute(0,2,3,1))


def decode(raw,scale,grid):
    xy = (raw[...,:2].sigmoid()*2-.5+grid)*STRIDES[scale]
    wh = (raw[...,2:4].sigmoid()*2).square()*ANCHORS[scale]
    return torch.cat([xy-wh/2,xy+wh/2],-1)


def iou(a,b):
    wh = (torch.minimum(a[...,2:],b[...,2:])-torch.maximum(a[...,:2],b[...,:2])).clamp_min(0)
    inter = wh.prod(-1)
    union = (a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter
    return inter/union.clamp_min(1e-6)


@torch.inference_mode()
def detect(net,images,minimum=.05):
    """Class-agnostic NMS keeps a wolf/other detection from also becoming prey."""
    parts=[]
    for k,raw in enumerate(net(images)):
        n,h,w,_=raw.shape
        y,x=torch.meshgrid(torch.arange(h,device=raw.device),torch.arange(w,device=raw.device),indexing='ij')
        boxes=decode(raw,k,torch.stack([x,y],-1)).clamp(0,128)
        cls,kind=raw[...,5:].softmax(-1).max(-1)
        score=raw[...,4].sigmoid()*cls
        parts.append(torch.cat([boxes,score[...,None],kind[...,None].float()],-1).reshape(n,-1,6))
    results=[]
    for det in torch.cat(parts,1):
        det=det[(det[:,4]>=minimum)&(det[:,2]>det[:,0])&(det[:,3]>det[:,1])]
        det=det[det[:,4].argsort(descending=True)[:64]]
        keep=[]
        while len(det) and len(keep)<16:
            box=det[0]
            keep.append(box)
            det=det[1:][iou(box[:4],det[1:,:4])<.45]
        results.append(torch.stack(keep).cpu() if keep else torch.empty((0,6)))
    return results
