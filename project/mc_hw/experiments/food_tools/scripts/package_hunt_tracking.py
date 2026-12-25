import argparse,torch
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args()
data=torch.load(a.source,map_location='cpu');data['tracking_enabled']=True
data.setdefault('tracking_metadata',{}).update(method='bounded center RGB template plus standard pose; local reacquisition; 160 tick anchor lifetime',privileged_inference=False)
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);torch.save(data,out)
