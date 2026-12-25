from cross04 import *
from hunt_probe import ROOT
from wood_close_signal import FrozenTrunkSignal,CHECKPOINT_SOURCE
from validate_hunt04 import OUT,guard
import json

@torch.inference_mode()
def stats(im,d,net):
    low=cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)
    mask=net._material_heat(low)>=0
    x,y,u,v=np.array(d['box'])/2
    ix=slice(max(0,int(x)),int(u)+1)
    iy=slice(max(0,int(y)),int(v)+1)
    r,g,b=low.astype(int).transpose(2,0,1)
    pale=(abs(r-g)<11)&(abs(g-b)<18)&(g>85)
    return np.round([mask[iy,ix].mean(),mask[:,ix].mean(),pale[iy,ix].mean(),pale[:,ix].mean(),(mask&pale)[iy,ix].mean(),(pale[:,ix].mean(0)).max()],3)
if __name__=='__main__':
    guard()
    torch.set_num_threads(1)
    net=FrozenTrunkSignal(ROOT/CHECKPOINT_SOURCE)
    bank={}
    for row in map(json.loads,(OUT/'hard_v1/scores.jsonl').read_text().splitlines()):
        s=row['seed']
        if s not in (9940,9941,9942,9912) or row['action']!='attempt':continue
        if s!=9912 and row['group']!='birch':continue
        if s not in bank:bank[s]=np.load(OUT/('9912/pairs.npz' if s==9912 else f'hard_v1/{s}/empty.npz'))['im' if s==9912 else 'frames']
        a=stats(bank[s][row['i']],row['target'],net)
        if s!=9912 or a[2]>.35:print(s,row['group'],a)
    print('47')
    p=OUT/'course/47'
    frames=np.load(p/'frames.npz')['frames']
    for r in map(json.loads,(p/'trace.jsonl').read_text().splitlines()):
        if r['action']=='attempt':print(r['tick'],stats(frames[r['tick']//4],r['target'],net))
