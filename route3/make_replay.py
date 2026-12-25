"""Build a self-contained HTML replay for one map result (new open_scan batch or any run)."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

PAGE = """<!doctype html><meta charset=utf-8><title>MineRL · SEED 号回放</title>
<style>body{background:#101821;color:#edf4fb;font:16px system-ui;margin:2vh auto;padding:0 16px;max-width:750px}button,a,select{display:inline-block;background:#233448;color:white;border:0;border-radius:7px;padding:7px 12px;margin:3px;cursor:pointer;text-decoration:none}button:hover,a:hover,#play{background:#087969}img{display:block;margin:auto;width:min(95%,56vh);image-rendering:pixelated}input{width:100%;accent-color:#69debe}div{margin:9px 0}strong{color:#69debe}small{color:#afc2d3}</style>
<strong>MineRL　SEED 号地图</strong>　<span id="run"></span>
<img id="view"><div id="info"></div><input type="range" id="bar" min="0" value="0">
<div><button id="play">暂停</button><button id="prev">上一帧</button><button id="next">下一帧</button>
<select id="rate"><option>1</option><option>2</option><option selected>4</option><option>8</option><option>16</option></select> 倍速　<span id="clock"></span></div>
<div id="jumps"></div><small>历史采样画面 · 按游戏刻播放，间隔内保留上一帧。空格播放或暂停，方向键逐帧。</small>
<script>
const frames=FRAMES, total=TOTAL, events=EVENTS;
const $=id=>document.getElementById(id);let t=0,i=-1,running=true,last=performance.now();
$('bar').max=total;
function paint(){let j=0,h=frames.length;while(j+1<h){let m=(j+h)>>1;if(frames[m][0]<=t)j=m;else h=m}
if(i!==j){i=j;let [tick,phase,act,life,food,wood,coal,pic]=frames[i];$('view').src='data:image/jpeg;base64,'+pic;
$('info').textContent=phase+' · '+act+'　生命 '+life+'　饱食 '+food+'　木 '+wood+'　煤 '+coal+'　画面刻 '+tick}
$('clock').textContent=Math.floor(t)+' / '+total+' 刻';$('bar').value=t;$('play').textContent=running?'暂停':'播放'}
function go(v){t=Math.min(total,Math.max(0,v));last=performance.now();paint()}
function step(n){running=false;go(frames[Math.max(0,Math.min(frames.length-1,i+n))][0])}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);$('bar').oninput=e=>go(+e.target.value);
$('play').onclick=()=>{running=!running;go(t>=total?0:t)};
for(let [k,v] of events){let b=document.createElement('button');b.textContent=k+' '+v;b.onclick=()=>go(v);$('jumps').append(b)}
document.onkeydown=e=>{if(['ArrowLeft','ArrowRight',' '].includes(e.key)){e.preventDefault();if(e.key===' ')$('play').click();else step(e.key==='ArrowLeft'?-1:1)}};
function loop(now){if(running){t=Math.min(total,t+Math.max(0,now-last)*.02*Number($('rate').value));if(t>=total)running=false;paint()}last=now;requestAnimationFrame(loop)}paint();requestAnimationFrame(loop)
</script>"""

NAMES = dict(explore='探索', wood='采木', craft='合成', tools='工具', hunt='狩猎', mine='采矿',
             night='庇护', eat='进食')


def make(batch, seed):
    root = batch / str(seed)
    result = json.loads((root / 'result.json').read_text())
    trace = {r['tick']: r for r in map(json.loads, (root / 'trace.jsonl').read_text().splitlines())}
    frames = []
    with np.load(root / 'frames.npz') as z:
        for tick, im in zip(z['ticks'], z['frames']):
            r = trace[int(tick)]
            buf = io.BytesIO()
            Image.fromarray(im).save(buf, 'JPEG', quality=92, subsampling=0)
            frames.append([int(tick), NAMES.get(r['phase'], r['phase']), r['macro'],
                           *[r['state'][k] for k in ('life', 'food', 'log', 'coal')],
                           base64.b64encode(buf.getvalue()).decode()])
    events = {r['start']: NAMES.get(r['phase'], r['phase']) for r in result.get('transitions', [])
              if r['start'] < result['ticks']}
    events.update({2400: '三木时限', 6000: '狩猎时限', 10000: '后段'})
    for k, name in [('log1', '首木'), ('log3', '三木'), ('pickaxe', '木镐')]:
        if k in result.get('times', {}):
            events[result['times'][k]] = name
    opening = result.get('opening') or {}
    for e in opening.get('events', []):
        events[e['tick']] = {'wood': '开场木', 'resume_course': '恢复路线'}.get(e['event'], e['event'])
    mining = result.get('mining') or {}
    shaft = (mining.get('shaft') or {}) if isinstance(mining, dict) else {}
    for e in shaft.get('events', [])[:12]:
        events[e[0]] = '矿井_' + e[1]
    hunt = result.get('hunt_line') or {}
    if hunt.get('origin'):
        events.setdefault(result.get('ticks', 0), '狩猎方向')
    html = (PAGE.replace('SEED', str(seed))
            .replace('TOTAL', str(result['ticks']))
            .replace('EVENTS', json.dumps([[n, t] for t, n in sorted(events.items())]))
            .replace('FRAMES', json.dumps(frames)))
    out = root / f'{seed}.html'
    out.write_text(html, encoding='utf8')
    print(out, len(frames), result['ticks'], len(html), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=Path, required=True)
    ap.add_argument('--seed', type=int, required=True)
    args = ap.parse_args()
    make(args.batch, args.seed)


if __name__ == '__main__':
    main()
