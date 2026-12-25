"""Summarize completed diagnostics and render evenly sampled trajectories."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
for folder in ('wood_baseline_20261210','wood_schema_fix_20261210','wood_feedback_control_20261210'):
    root=ROOT/'diagnostics'/folder
    if not root.exists():continue
    rows=[]
    for episode in sorted(root.iterdir()):
        if not episode.is_dir() or not (episode/'result.json').exists():continue
        result=json.loads((episode/'result.json').read_text())
        trace=[json.loads(x) for x in (episode/'trace.jsonl').read_text().splitlines()]
        result['safety_decisions']=sum(x['proposed'] is None or x['proposed']!=x['macro'] for x in trace)
        result['downward_swing_ticks']=sum(x['end_tick']-x['tick'] for x in trace if x['macro'] in ('chop','attack') and x['state']['pitch']>45)
        result['dirt_gain_during_swing']=sum(max(0,x['end_state']['dirt']-x['state']['dirt']) for x in trace if x['macro'] in ('chop','attack'))
        rows.append(result)
        frames=np.load(episode/'frames.npz')
        ids=np.unique(np.linspace(0,len(frames['frames'])-1,8,dtype=int))
        canvas=Image.new('RGB',(4*192,2*220),'white');draw=ImageDraw.Draw(canvas)
        for j,i in enumerate(ids):
            x,y=(j%4)*192,(j//4)*220
            canvas.paste(Image.fromarray(frames['frames'][i]).resize((192,192)),(x,y))
            tick=int(frames['ticks'][i]); r=trace[min(i,len(trace)-1)]
            draw.text((x+3,y+193),'t=%d %s'%(tick,r['macro']),fill='black')
            draw.text((x+3,y+205),'logs=%g pitch=%g'%(r['state']['log'],r['state']['pitch']),fill='black')
        canvas.save(episode/'montage.jpg')
    (root/'analysis.json').write_text(json.dumps(rows,indent=2))
    for r in rows:
        print(folder,r['seed'],r['mode'],'logs',r['final_state']['log'],'3logs',r['third_log_tick'],'dirt',r['final_state']['dirt'],'safety',r['safety_decisions'],'down_swing',r['downward_swing_ticks'])
