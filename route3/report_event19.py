import numpy as np
from pathlib import Path
import json
from open_scan import Opening
from student_opening import ACTIONS
HERE=Path(__file__).resolve().parent
out=HERE/'event19_live'
read=lambda p:json.loads(p.read_text())
rows=['# 神经网络开局选择的独立实测','','只用 bc0.pt 决策。游戏运行期间未调用老师选择器。以下一致性在事后用学生到达的观测重放老师，比较的是同一输入的选择，不能据此推断老师独立运行的成绩。','','|地图|类型|决策次数|分歧|首个探索刻|32 格刻|第 3 木刻|最大半径|','|---|---|---:|---:|---:|---:|---:|---:|']
for seed in read(out/'config.json')['seeds']:
    d=out/str(seed)
    if not (d/'decisions.json').exists():continue
    r=read(d/'result.json')
    a=read(d/'decisions.json')
    changes=a['changes']
    first=next((t for t,name in changes if name=='explore'),'无')
    diffs=[]
    state=Opening()
    if a['decisions']:
        with np.load(d/'student.npz') as z:
            for t,v,m,y in zip(z['ticks'],z['vec'],z['mask'],z['actions']):
                state.goal=round(float(v[3])*4)
                state.scanning=bool(v[7])
                state.turns=round(float(v[8])*12)
                expected=state.step(int(t),dict(log=round(float(v[2])*4),dist=float(v[1])*32),
                        bool(v[11]),bool(v[9]),bool(v[10]))
                if ACTIONS[y]!=expected:diffs.append(int(t))
    (d/'disagreement.json').write_text(json.dumps(diffs))
    rows.append(f"|{seed}|{'复测' if a['same_spawn'] else '新图'}|{a['decisions']}|{len(diffs)}|{first}|{r['marks']['explore'].get('dist32','无')}|{r['times'].get('log3','无')}|{r['radius1600']:.2f}|")
rows+=['','网络为两层 64 单元 MLP，只让扫描状态、树干检测、是否已进入联合阶段、该阶段是否忙于采木、该阶段是否发现过树干或材质这五项进入模型。时间分段、记忆更新、合法动作和底层动作仍由程序提供。按地图分组，训练 8 图、开发验证 4 图。新图不参与拟合。']
(out/'REPORT.md').write_text(chr(10).join(rows),encoding='utf8')
print(chr(10).join(rows[6:-2]))
