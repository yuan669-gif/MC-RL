from pathlib import Path
from PIL import Image
import base64,io,json,numpy as np
import sys
p=Path(sys.argv[1])
page="""<!doctype html><meta charset=utf-8><title>MineRL · SEED 号回放</title>
<style>body{background:#101821;color:#edf4fb;font:16px system-ui;margin:2vh auto;padding:0 16px;max-width:750px}button,a,select{display:inline-block;background:#233448;color:white;border:0;border-radius:7px;padding:7px 12px;margin:3px;cursor:pointer;text-decoration:none}button:hover,a:hover,#play{background:#087969}img{display:block;margin:auto;width:min(95%,56vh);image-rendering:pixelated}input{width:100%;accent-color:#69debe}div{margin:9px 0}strong{color:#69debe}small{color:#afc2d3}</style>
<strong>MineRL　SEED 号地图</strong>　·　新版联合测试
<nav style="display:flex;flex-wrap:wrap;margin:6px 0">MAPS</nav>
<img id="view"><div id="info"></div><input type="range" id="bar" min="0" value="0">
<div><button id="play">暂停</button><button id="prev">上一帧</button><button id="next">下一帧</button>
<select id="rate"><option>1</option><option>2</option><option selected>4</option><option>8</option><option>16</option></select> 倍速　<span id="clock"></span></div>
<div id="jumps"></div><small>历史采样画面 · 按游戏刻播放，间隔内保留上一帧。空格播放或暂停，方向键逐帧。</small>
<script>
const frames=FRAMES, total=TOTAL, events=EVENTS;
const $=id=>document.getElementById(id);let t=0,i=-1,running=true,last=performance.now();
$('bar').max=total;
function paint(){let j=0,h=frames.length;while(j+1<h){let m=(j+h)>>1;if(frames[m][0]<=t)j=m;else h=m}
if(i!==j){i=j;let [tick,phase,act,life,food,wood,coal,meat,stone,pic]=frames[i];$('view').src='data:image/jpeg;base64,'+pic;
$('info').textContent=phase+' · '+act+'　生命 '+life+'　饱食 '+food+'　木 '+wood+'　肉 '+meat+'　圆石 '+stone+'　煤 '+coal+'　画面刻 '+tick}
$('clock').textContent=Math.floor(t)+' / '+total+' 刻';$('bar').value=t;$('play').textContent=running?'暂停':'播放'}
function go(v){t=Math.min(total,Math.max(0,v));last=performance.now();paint()}
function step(n){running=false;go(frames[Math.max(0,Math.min(frames.length-1,i+n))][0])}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);$('bar').oninput=e=>go(+e.target.value);
$('play').onclick=()=>{running=!running;go(t>=total?0:t)};
for(let [k,v] of events){let b=document.createElement('button');b.textContent=k+' '+v;b.onclick=()=>go(v);$('jumps').append(b)}
document.onkeydown=e=>{if(['ArrowLeft','ArrowRight',' '].includes(e.key)){e.preventDefault();if(e.key===' ')$('play').click();else step(e.key==='ArrowLeft'?-1:1)}}
function loop(now){if(running){t=Math.min(total,t+Math.max(0,now-last)*.02*Number($('rate').value));if(t>=total)running=false;paint()}last=now;requestAnimationFrame(loop)}paint();requestAnimationFrame(loop)
</script>"""
names=dict(explore='探索',wood='采木',craft='合成',tools='工具',hunt='狩猎',mine='采矿',night='庇护',eat='进食')
for seed in sys.argv[2:]:
    root=p/seed
    result=json.loads((root/'result.json').read_text())
    trace={r['tick']:r for r in map(json.loads,(root/'trace.jsonl').read_text().splitlines())}
    frames=[]
    with np.load(root/'frames.npz') as z:
        for tick,im in zip(z['ticks'],z['frames']):
            r=trace[int(tick)]
            buf=io.BytesIO()
            Image.fromarray(im).save(buf,'JPEG',quality=92,subsampling=0)
            phase=names.get(r['phase'],r['phase'])
            if r['detail'].get('skill')=='opening_wood':phase='开局采木'
            if r['macro']=='spawn_scan':phase='开局找树'
            frames.append([int(tick),phase,r['macro'],*[r['state'][k] for k in ('life','food','log','coal','meat','cobblestone')],base64.b64encode(buf.getvalue()).decode()])
    events={r['start']:names.get(r['phase'],r['phase']) for r in result['transitions'] if r['start']<result['ticks']}
    events.update({2400:'三木时限',6000:'狩猎时限',5000:'返程检查'})
    if 'outward' in result.get('opening',{}):
        events.update({0:'开局',1000:'综合判断窗口',1600:'探索时限'})
        dist32=result['marks']['explore'].get('dist32')
        if dist32 is not None:events[dist32]='走满 32 格'
    for k,name in [('log1','首木'),('log3','三木'),('pickaxe','木镐'),('meat','肉入包'),('coal','煤入包')]:
        if k in result['times']:events[result['times'][k]]=name
    for macro,label in [('hit_pause','首次命中反馈'),('hunt_return','狩猎返程'),('return_home','返回出生点'),('shaft_dig','开挖'),('mine_walk','矿道'),('chop','首次挥砍')]:
        when=next((t for t,r in trace.items() if r['macro']==macro),None)
        if when is not None:events.setdefault(when,label)
    for t in result.get('hunt_line',{}).get('hits',[]):events[t]='受击反馈'
    for phase in ('hunt','night'):
        start=next((t for t,r in trace.items() if r['phase']==phase),None)
        if start is not None:events[start]=names[phase]
    if 'placed' in result['times']:events[result['times']['placed']]='放工作台'
    events={t:v for t,v in events.items() if t<=result['ticks']}
    html=page.replace('SEED',seed).replace('TOTAL',str(result['ticks'])).replace('EVENTS',json.dumps([[n,t] for t,n in sorted(events.items())])).replace('FRAMES',json.dumps(frames))
    nav=''
    if len(sys.argv)>3:
        for other in sys.argv[2:]:
            active=' style="background:#087969" aria-current="page"' if other==seed else ''
            nav+=f'<a href="{int(other)}.html"{active}>{int(other)}</a>'
        if (p/'opening.html').exists():nav+='<a href="opening.html">总表</a>'
    (p/(seed+'.html')).write_text(html.replace('MAPS',nav,1),encoding='utf8')
    print(seed,len(frames),result['ticks'],len(html))
