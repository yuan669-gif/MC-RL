"""Audit independent confirmation before allowing the smallest (chicken) threshold."""
from probe_near03 import *
from active_hunt import Vision,crop,torch
import csv
@torch.inference_mode()
def run():
    guard()
    verifier=Vision().verifier
    def classify(im,b):
        p=verifier(torch.from_numpy(crop(im,b)[None])).softmax(1)[0].tolist()
        return int(np.argmax(p))
    for seed in SEEDS:
        p=OUT/str(seed)
        im=np.load(p/'rgb.npz')['im']
        data=json.loads((p/'cache.json').read_text())
        rows=list(csv.DictReader((p/'comparison.csv').open()))
        count={}
        for r in rows:
            if r['scheme']!=('F' if seed==9894 else 'E') or r['attack']!='1' or r['pred']!='chicken':continue
            i=int(r['i'])
            det=min(data[i]['yolo03'],key=lambda d:abs(d['crop_wolf']-float(r['crop_wolf']))+abs(d['score_raw']-.3*d['water_risk']-float(r['score'])))
            pred=classify(im[i],det['box'])
            count[(i,r['k'])]=pred
        print(seed,count)
    for s in range(9895,9899):
        p=OUT/'live'/str(s)
        im=np.load(p/'frames.npz')['frames']
        rows=[json.loads(r) for r in (p/'trace.jsonl').read_text().splitlines()]
        print(s,[(r['tick'],classify(im[j],r['target']['box'])) for j,r in enumerate(rows) if r['action']=='attempt'])
if __name__=='__main__':run()
