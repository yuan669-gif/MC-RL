"""Export original RGB frames + matching logged actions to one portable HTML file."""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent / 'arms01'
# A case consists of a category, replay folder, requested ticks, title and evidence.
CASES = [
    ('采矿', 'bc/607', [6008,7400,8600,9988,10988], '开挖偏离，后来站回矿道',
     '开挖时 X 的小数部分为 0.919，树干阻挡。9988 刻进入平挖时已变为 0.382，拿到圆石但没拿到煤。'),
    ('过夜', 'dapg/607', [6000,11200,19200,19904,19968,20096,20224], '岸边的坑未能封顶',
     '很长时间朝坑底看，19905 刻开始连续受伤，画面有僵尸样轮廓。整局最低氧气为 255，死亡前没有确认封顶。'),
    ('狩猎', 'bc/211', [3164,3168,3912,3916,3952,3956,3964,3968], '命中后触发避险，仍捡到肉',
     '两次红闪后立刻出现 lava_turn。3956 刻近处可见猪与掉落物，3965 刻登记肉入包。留意画面中出现掉落物与背包计数变化的时间差。'),
    ('狩猎', 'dapg/211', [4046,4050,4078,4084,4134,4878,5234,5238,5306], '猪、工作台与落在草上的肉',
     '4078 刻挥剑后避险转身。4878 刻准星对着工作台。5234 刻再次打到猪，5306 刻地上疑似肉类掉落物，背包计数一直为零。'),
    ('狩猎', 'dapg/11', [3900,3904,3996,4020,4024,4048,4060], '红闪后猪还活着',
     '两次命中后仍有活猪近景。视野中失去目标和击杀是两件事，不能仅靠短暂消失就结束追击。'),
    ('狩猎', 'bc/47', [1588,1600,1656,2860,5856], '南瓜旁反复避岩浆',
     '对照南瓜、树干和树叶。1588 刻后水平位置基本不变，反复转向。安全检测需要结合落点和跨帧证据。'),
    ('狩猎', 'rules/83', [1268,1272,1276,1280], '狩猎前已有肉',
     '1274 刻出现入包记录，早于拿到木剑。该局有狩猎分，不能归因于主动击杀。'),
    ('狩猎', 'dapg/401', [2408,2412,2428,2432,2684], '误将马当作牛',
     '2408 和 2428 刻都标记为牛，画面却能看到马。两次攻击都有红闪，仍不能认定目标会掉肉。'),
    ('狩猎', 'rules/401', [2720,3268,3272,3304,3312,4472,4544,4568,4768,5104,5368], '马群引发连续误击',
     '这一局记录了八次红闪，目标都被归为牛。多次近景可以看见马的长颈和扬蹄。全局没有肉入包。'),
    ('狩猎', 'rules/607', [1213,1217,2269,2273,2749,2753,2773,3825,3837,3845,3848], '隔了一千多刻才捡到肉',
     '命中羊后，2773 刻出现粒子与疑似掉落物。3825 刻再次看到草地上的肉，3848 刻才入包，前一动作是瞄准。无法确认两次看到的一定是同一物品。'),
    ('探索与采木', 'bc/149', [128,150,157,160,184,2398,2752,3193], '近处树干被放弃',
     '对准有藤蔓的树干后，材质判断没有放行。160 刻回到探索，184 刻树皮占满视野，整局没有首木。'),
    ('探索与采木', 'rules/149', [0,400,2940,2968,2982,3006,3048], '从树冠跌落',
     '测深未确认落点后又开始向前摆脱障碍。角色从 Y=89 跌至 71，生命降至 5，随即进入庇护。'),
    ('探索与采木', 'bc/211', [1363,1590,1715,1841,1921,1930,1948,3078], '树叶间的拾取与落差',
     '两块原木先后可见，1921 刻一次入包两木。拾取期间仍从树冠摔落，3078 刻才拿到第三块。'),
    ('探索与采木', 'dapg/211', [0,801,819,1600,2153,2409,2818,2937,3112], '离探索目标还差一格多',
     '801 刻接近 32 格阈值，遇到陡坡避让，随后未完成探索。第三块木头晚于 2400 刻。'),
    ('探索与采木', 'bc/307', [687,1616,2903], '反复接近白桦却没有开砍',
     '1616 刻树干检测置信度 0.597，材质分 0.071。多次靠近与绕行之后仍未开始砍伐。'),
    ('探索与采木', 'dapg/307', [1356,1428,1465,1816], '砍断后被树桩挡住',
     '这局有砍伐和拾取动作，但前方树桩挡路，拾取超时后背包仍为零。'),
    ('采矿', 'bc/11', [6000,6051,8000,10595], '窄沟边长时间踏步',
     '第一次挥镐时横向小数为 0.152，整个人无法直接走进一格宽的矿道。看左侧树叶和坐标变化。'),
    ('采矿', 'rules/47', [6000,7440,8400,10516], '已经挖出石块，人仍在沟沿',
     '画面里能看到沟内石质方块和掉落物，矿段圆石为零。先让角色走进矿道，才能可靠拾取。'),
    ('采矿', 'rules/11', [6000,6569,7200,8452,8925], '成功到达暗石巷',
     '第 6 层获得圆石，再向下两层后平挖。圆石峰值 31，唯一的木镐耗尽，仍未获得煤。'),
    ('采矿', 'rules/211', [344,6020,6656,7160,10590], '高度下降未必是下矿',
     '从树冠开始挖掘。两次跌落分别损失 6 点和 8 点生命，最后仍处在露天。'),
    ('采矿', 'dapg/503', [6000,6952,7172,7264,7612,7756,7784,7799,7863], '一把木镐打通煤炭火把',
     '采矿从 Y=76 开始。拿到圆石后再向下两格，7172 刻在 Y=63 转平挖，之后前进近 7 格。7786 刻获得煤，7799 刻放好火把。'),
    ('采矿', 'rules/607', [3848,4900,6100,7308], '沿沟边挖光一把镐',
     '横向小数约 0.19，沿草地挖了很长一条沟，自己却仍在地面。镐已耗尽，圆石为零。增加第二把镐不能解决走偏。'),
    ('过夜', 'dapg/149', [10564,11541,11940,21600,21861,21921,22000,22800], '顶上有遮挡，侧面仍暴露',
     '11541 刻封顶，画面仍能从侧上方看到天空。夜间出现骷髅样轮廓和箭形物体，反复受伤后死亡。'),
    ('过夜', 'bc/307', [6000,11202,14500,14895,14917,15317], '封顶时怪物已贴身',
     '日落前未成功封顶，14895 刻近处可见僵尸。封顶确认后依然连续受伤。'),
    ('过夜', 'dapg/307', [6000,13200,15240,15256,15289,15316,15715], '延迟封顶与持续受伤',
     '长时间留在坑边，15240 刻受到攻击，确认封顶后也没有脱离危险。'),
    ('过夜', 'dapg/401', [10996,11400,13600,15757,15992], '在水中交接，没能上岸',
     '采矿结束时已落水，之后反复上浮、潜行，没有完成封顶。受伤时氧气充足，无法仅凭水下画面归因于溺水。'),
    ('过夜', 'bc/503', [11000,11253,11475,12803,20099,23979], '没确认封顶也存活整天',
     '多次尝试放置泥土后仍可见天空。虽然最终存活，封顶里程碑没有达成。'),
]


def encode(frame):
    f = io.BytesIO()
    Image.fromarray(frame).save(f, 'PNG')
    return base64.b64encode(f.getvalue()).decode('ascii')


def export():
    cases = []
    for group, folder, ts, title, note in CASES:
        path = ROOT / folder
        with np.load(path / 'frames.npz') as data:
            ticks, frames = data['ticks'], data['frames']
        with (path / 'trace.jsonl').open(encoding='utf8') as f:
            trace = {r['tick']: r for r in map(json.loads, f)}
        points = []
        for t in ts:
            i = int(np.argmin(np.abs(ticks.astype('int64') - t)))
            actual = int(ticks[i])
            if points and actual == points[-1]['tick']:
                continue
            r = trace[actual]
            s = r['state']
            stats = {k:round(s[k],2) for k in ['x','y','z','life','food','log','meat','cobblestone','coal']}
            points.append(dict(tick=actual, image=encode(frames[i]), action=r['macro'],
                               phase=r['phase'], hand=s['hand'], stats=stats))
        cases.append(dict(group=group, folder=folder, title=title, note=note, points=points))
    out = ROOT / 'frames.html'
    out.write_text(TEMPLATE.replace('__DATA__',json.dumps(cases,ensure_ascii=False)),encoding='utf8')
    print(len(cases), 'cases,',sum(len(c['points']) for c in cases),'frames,',out.stat().st_size,'bytes')


TEMPLATE = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>路线 3 · 对局关键帧</title>
<style>
*{box-sizing:border-box}body{background:#101919;color:#f4f3e8;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;margin:0}
main{max-width:1180px;padding:28px 4vw;margin:auto}small,a{color:#a0d1ba}h1,h2,p{margin:.35em 0}h1{font-size:1.8em}h2{font-size:1.36em}
button{cursor:pointer;background:#243634;border:1px solid transparent;color:#ddede4;border-radius:7px;padding:8px 14px;font:inherit}
button:hover,button:focus-visible{border-color:#a2e8c3}button[aria-pressed=true]{color:#082921;background:#93e2b7}button:disabled{opacity:.43}
nav,#strip,.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:12px 0}
#choices button{font-size:.85em;padding:6px 10px}article{display:grid;grid-template-columns:1fr 1fr;gap:26px;margin-top:24px}
img{image-rendering:pixelated;display:block;width:100%}#hero{background:black;aspect-ratio:1;max-width:512px}
#strip button{padding:4px;font:13px monospace;width:80px}#strip img{margin-bottom:5px}
#stats{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:16px}
#stats div{background:#1c2b2a;padding:7px 12px;border-radius:7px}b{display:block;font:600 18px/1.5 monospace}
#info{font-family:monospace;color:#f5da99;overflow-wrap:anywhere}footer{font-size:14px;color:#a4b6b3;margin-top:22px}
@media(max-width:730px){article{grid-template-columns:1fr;gap:8px}main{padding:14px}button{font-size:14px}}
</style><main>
<small>路线 3　/　十图对照　/　原始观测</small><h1>关键帧复盘</h1>
<nav id="groups" aria-label="阶段"></nav><nav id="choices" aria-label="选择片段"></nav>
<article><img id="hero" alt="游戏原始观测"><section>
<small id="ref"></small><h2 id="title"></h2><p id="note"></p>
<div class="row"><button id="prev" aria-label="上一帧">←</button><strong id="tick"></strong><button id="next" aria-label="下一帧">→</button></div>
<div id="info"></div><div id="stats"></div>
<div class="row"><a id="log">动作记录</a><a id="result">本局结果</a></div>
</section></article><div id="strip"></div>
<footer>点击缩略图或按左右方向键。显示的是实际存档刻，帧间距不固定。画面来自 128 × 128 标准观测，按像素放大。每张图对应本刻的状态和将要执行的动作。组名仅指庇护阶段的决策方式。<br>
<a href="REPORT.md">三组得分</a>　<a href="trace_summary.csv">分局统计</a></footer></main>
<script>
const cases=__DATA__, el=id=>document.getElementById(id), groups=[...new Set(cases.map(c=>c.group))];
const labels={x:"X",y:"Y",z:"Z",life:"生命",food:"饱食",log:"原木",meat:"肉",cobblestone:"圆石",coal:"煤炭"};
let c=cases[0], i=0;
function btn(id,txt,selected,fn){
 const b=document.createElement("button");b.textContent=txt;b.setAttribute("aria-pressed",String(selected));
 b.onclick=fn;el(id).appendChild(b);return b;
}
function ref(a){const [arm,seed]=a.folder.split("/");return seed+" · "+({rules:"规则",bc:"BC",dapg:"DAPG"})[arm];}
function choose(a){
 c=a;el("groups").replaceChildren();el("choices").replaceChildren();el("strip").replaceChildren();
 groups.forEach(g=>btn("groups",g,c.group===g,()=>choose(cases.find(v=>v.group===g))));
 cases.filter(v=>v.group===c.group).forEach(v=>btn("choices",ref(v),c===v,()=>choose(v)));
 ["title","note"].forEach(k=>el(k).textContent=c[k]);el("ref").textContent=ref(c);
 el("log").href=c.folder+"/trace.jsonl";el("result").href=c.folder+"/result.json";
 c.points.forEach((f,j)=>{const b=btn("strip",f.tick,false,()=>show(j));const img=new Image();
 img.src="data:image/png;base64,"+f.image;img.alt="";b.prepend(img)});show(0);
}
function show(j){
 if(j<0||j>=c.points.length)return;i=j;const f=c.points[i];
 el("hero").src="data:image/png;base64,"+f.image;el("tick").textContent="第 "+f.tick+" 刻";
 el("info").textContent=[f.phase,f.action,f.hand].join("   /   ");
 el("prev").disabled=!i;el("next").disabled=i===c.points.length-1;
 el("stats").replaceChildren();
 Object.entries(f.stats).forEach(([k,v])=>{const d=document.createElement("div"),b=document.createElement("b");
 d.textContent=labels[k];b.textContent=v;d.appendChild(b);el("stats").appendChild(d)});
 Array.from(el("strip").children).forEach((b,k)=>b.setAttribute("aria-pressed",String(k===j)));
}
el("prev").onclick=()=>show(i-1);el("next").onclick=()=>show(i+1);
document.onkeydown=e=>{if(e.key==="ArrowLeft")show(i-1);if(e.key==="ArrowRight")show(i+1)};choose(c);
</script></html>"""

if __name__ == '__main__':
    export()
