from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
import sys

def sheet(path, ticks):
    saved = np.load(path/'frames.npz')
    rows = [json.loads(line) for line in (path/'trace.jsonl').read_text().splitlines()]
    result = Image.new('RGB', (5*161, ((len(ticks)+4)//5)*182), '#131926')
    draw = ImageDraw.Draw(result)
    for i, t in enumerate(ticks):
        idx = int(np.abs(saved['ticks'][:-1]-t).argmin())
        r = rows[idx]
        assert r['tick']==saved['ticks'][idx]
        x, y = (i%5)*161, (i//5)*182
        result.paste(Image.fromarray(saved['frames'][idx]).resize((160,160),0),(x,y))
        action = r.get('water_recovery') or r['macro']
        draw.text((x+3,y+162),str(r['tick'])+' '+action,fill='white')
    result.save(path/'decisions.png')

if __name__=='__main__':
    sheet(Path(sys.argv[1]), list(map(int,sys.argv[2:])))
