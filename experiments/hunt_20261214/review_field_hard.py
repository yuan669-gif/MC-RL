"""Reproduce the field_02 vs field_03 audit after the serial test exits."""
import csv
import json
import numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
import review_field_transfer as audit

root = Path(__file__).resolve().parent
d = root/'native_128'
p = d/'hard_01'


def review():
    audit.OUT = d/'field_03'
    audit.PREV = d/'field_02'
    audit.LOG = root.parents[1]/'logs/hard_field_03.log'
    audit.main()
    rows = []
    for run in ('field_02','field_03'):
        with (d/run/'summary.csv').open() as f:
            for summary in csv.DictReader(f):
                seed = summary['seed']
                path = d/run/seed
                trace = audit.prior.trace(path)
                y = np.array([r['xyz'][1] for r in trace])
                mins = np.minimum.accumulate(y[::-1])[::-1]
                falls = max((h-y[i:i+8].min() for i,h in enumerate(y)))
                rows.append(dict(run=run,seed=seed,first_meat=summary['ticks'] if summary['end']=='meat' else '',
                    meat=summary['items'],seen=summary['seen'],attempts=summary['attempts'],
                    shifts=summary['shifts'],lowest_y=round(float(mins[0]),1),
                    largest_descent_28ticks=round(float(falls),1),
                    longest_aim=summary['aim_ticks'],radius=summary['radius'],life=summary['life']))
    audit.write('comparison.csv',rows)


def panels():
    rows=list(csv.DictReader((p/'field_replay.csv').open()))
    pairs={ (r['run'],int(r['seed']),int(r['tick'])):r for r in rows}
    def panel(name,refs,columns):
     im=Image.new('RGB',(columns*164,204*((len(refs)+columns-1)//columns)),'#182435')
     draw=ImageDraw.Draw(im)
     cache={}
     for j,(run,s,t) in enumerate(refs):
      if (run,s) not in cache: cache[run,s]=np.load(d/run/str(s)/'frames.npz')['frames']
      frame=cache[run,s][t//4]
      r=pairs[run,s,t]
      x,y=j%columns*164+2,j//columns*204+2
      im.paste(Image.fromarray(frame).resize((160,160),0),(x,y))
      if name=='animal_replay':
       for key,col in [('old_','#ffc858'),('','#54ffd1')]:
        if float(r['old' if key else 'new'])<.45: continue
        xx,yy=x+1.25*float(r[key+'x']),y+1.25*float(r[key+'y'])
        rad=9 if key else 6
        draw.ellipse((xx-rad,yy-rad,xx+rad,yy+rad),outline=col,width=2)
       draw.text((x,y+164),f"{s} t{t} {r['action']}",fill='white')
       draw.text((x,y+179),f"old {float(r['old']):.2f}",fill='#ffc858')
       draw.text((x+76,y+179),f"new {float(r['new']):.2f}",fill='#54ffd1')
      else:
       risk=float(r['risk'])
       draw.text((x,y+164),f"{s} t{t} {r['action']}",fill='white')
       draw.text((x,y+179),f"risk {risk:.3f}",fill='#ff9768' if risk>=.4 else '#9edadd')
     im.save(p/(name+'.png'))
    panel('animal_replay',[('field_01',s,t) for s,t in [(8521,432),(8521,436),(8522,484),(9130,228),(9132,1024)]]+[('field_02',s,t) for s,t in [(8520,280),(8521,764),(8522,608),(9130,1096),(9131,744)]],5)
    panel('drop_replay',[('field_02',8522,t) for t in [284,288,292,296,300,304,552,556,560,564,568,580]]+[('field_02',s,t) for s,t in [(9131,256),(9131,260),(9131,376),(8520,304),(8521,440),(9132,180)]],6)


if __name__=='__main__':
    review()
    panels()
