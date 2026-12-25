from pathlib import Path
import json
root=Path(__file__).resolve().parent/'paired_aim19'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
def score():
    rows=['# 新图瞄准对照','','两组均使用冻结的开局 BC。同一张地图交替安排自然出生与复用姿态，预算 800 刻。规则组由原控制器转向，学生组由决策树在许可的瞄准窗口选择方向。若前进和转向意见冲突，保持原动作。脱困和生命保护不交给学生。规则组同时记录学生建议，未用于执行。','','|地图|转向来源|候选数|许可转向数|方向分歧|移动冲突|首木刻|三木刻|四木刻|结束生命|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    out={'rules':[],'bc':[]}
    changes=[]
    for seed in read(root/'config.json')['seeds']:
        for arm in ('rules','bc'):
            d=root/arm/str(seed)
            z=read(d/'result.json')
            assert z['aim_active']==(arm=='bc')
            if arm=='rules':spawn=z['spawn']
            else:assert spawn==z['spawn']
            out[arm].append(z)
            c=z['aim_counts']
            times=z['times']
            title='原控制器' if arm=='rules' else '学生'
            cols=[seed,title]+[c.get(k,0) for k in ('eligible','directions','turn_difference','motion_guard')]+[times.get('log'+str(k),'无') for k in (1,3,4)]+[round(z['final']['life'],2)]
            rows.append('|'+'|'.join(map(str,cols))+'|')
            if z['aim_diff']:changes.append([seed,arm,z['aim_diff']])
    rows+=['','许可转向数按技能内部选择计，安全模块仍可能接管。方向分歧仅计学生和规则都建议转向且方向或幅度不同。']
    for arm,arr in out.items():
        label='原控制器' if arm=='rules' else '学生'
        n=[sum('log'+str(k) in z['times'] for z in arr) for k in (1,3,4)]
        count=lambda k:sum(z['aim_counts'].get(k,0) for z in arr)
        rows.append(f"- {label}组首木 {n[0]}/4，三木 {n[1]}/4，四木 {n[2]}/4，许可转向 {count('directions')} 次，方向分歧 {count('turn_difference')} 次。")
    (root/'REPORT.md').write_text(chr(10).join(rows),encoding='utf8')
    (root/'diff.json').write_text(json.dumps(changes,indent=2))
    print(chr(10).join(rows[6:]))
if __name__=='__main__':score()

