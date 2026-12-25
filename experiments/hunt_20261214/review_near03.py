"""Frozen single-frame decisions with a fresh controller or a simulated prior lock."""
from probe_near03 import *
from tight_hunt import make_tight_hunter,in_reach
from check_active import obs
from collections import Counter
import csv

def eligible(k,b):
    if k in ('empty','wolf') or not b:return False
    x,y,u,v=b
    return x<=64<u and y<=64<v and in_reach(dict(cx=(x+u)/2,cy=(y+v)/2,w=u-x,h=v-y,kind=k))

def evaluate(seed,extra=False):
    guard()
    p=OUT/str(seed)
    cache=json.loads((p/'cache.json').read_text())
    frames=np.load(p/'rgb.npz')['im']
    results=[]
    for i,(im,r) in enumerate(zip(frames,cache)):
        k,g,b=r['k'],r['g'],r['b']
        for scheme in ('ABCDEF' if extra else 'ABCD'):
            cand=r['B_final' if scheme in 'AB' else 'yolo03']
            det=[dict(a,score=a['score_raw']-(.3 if scheme in 'BDEF' else 0)*a['water_risk']) for a in cand]
            if scheme in 'EF':
                from refined03 import refine
                det=refine(im,det,r['B_final'],strict=scheme=='F')
            for link in (0,1):
                a=make_tight_hunter(lambda _:det)
                if link:
                    a.last=0
                    a.start=0
                    a.count=1
                row,m=a.choose(obs(im),4)
                d=row.get('target',{})
                attack=bool(m.get('attack'))
                if attack:assert d['box_area']>=d['min_area'] and row['centered'] and not row['wolf_conflict']
                match=bool(d and (not b or (b[0]<=d['cx']<=b[2] and b[1]<=d['cy']<=b[3])))
                results.append(dict(i=i,scheme=scheme,link=link,k=k,g=g,eligible=int(eligible(k,b)),match=int(match),
                    attack=int(attack),aimed=int(attack and (not b or b[0]<=64<b[2] and b[1]<=64<b[3])),
                    pred=d.get('kind',''),wolf=d.get('wolf',''),crop_wolf=d.get('crop_wolf',''),score=d.get('score','')))
    with (p/('comparison.csv' if extra else 'base.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    print('each group: chosen/attack fresh then linked')
    for group in ('shore','land','wolf','old_wolf','water_empty','water_prey','paired_empty','other_empty','eligible'):
        def test(r):
            if group=='eligible':return r['eligible']
            if group in ('shore','land'):return r['g']==group and r['k'] not in ('wolf','empty')
            if group=='wolf':return r['k']=='wolf' and r['g']!='old_wolf'
            if group=='paired_empty':return r['g'] in ('shore','land') and r['k']=='empty'
            return r['g']==group
        subset=[r for r in results if test(r)]
        print(group,len(set(r['i'] for r in subset)),end=' ')
        for s in ('ABCDEF' if extra else 'ABCD'):
            print(s,end=' ')
            for link in (0,1):
                rows=[r for r in subset if r['scheme']==s and r['link']==link]
                print(sum(x['match'] for x in rows),sum(x['aimed'] for x in rows),end=';')
        print()
if __name__=='__main__':evaluate(int(sys.argv[1]),'--extra' in sys.argv)
