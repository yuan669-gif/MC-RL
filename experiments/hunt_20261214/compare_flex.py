"""Side by side reports with actual inventory timestamps, not phase labels."""
from pathlib import Path
import json
p=Path(__file__).resolve().parent/'native_128'
def line(run,seed):
    path=p/run/str(seed)/'result.json'
    if not path.exists():return [run,seed,'未完成']+['—']*10
    r=json.loads(path.read_text())
    t=r['times']
    c=next((s['start'] for s in r['transitions'] if s['phase']=='craft' and s['reason']!='insufficient_material'),None)
    wait=c-t['log3'] if c is not None and 'log3' in t else None
    return [run,seed,r['marks']['explore'].get('dist32'),t.get('log1'),t.get('log3'),t.get('log4'),
            c,wait,t.get('wield'),t.get('meat'),r['marks']['eat'].get('ate'),r.get('vine_clears'),r['final']['life']]
if __name__=='__main__':
    rows=[line(run,s) for s in [149,211,11,401,23] for run in ['joint06','joint07']]
    out=['# 弹性第四木复测','',
         '时间为开局累计游戏刻。探索只计 1600 刻前的达标，三木限时为 2400 刻。合成时刻取控制器实际进入合成阶段的时间，跳过材料不足的空阶段。末列为结束时生命值。','',
         '|轮次|地图|探索|首木|三木|四木|开始合成|第三木至合成|持剑|肉入包|进食|覆盖物变化|生命|',
         '|'+'---|'*13]
    for row in rows:out.append('|'+'|'.join(str(v) if v is not None else '—' for v in row)+'|')
    out.extend(['','两次使用同一组地图，各次自然出生位置和动物分布可能不同。覆盖物变化表示控制器检测到准星中央绿色遮挡消失且仍确认树干，并非环境提供的藤蔓标签。'])
    (p/'joint07'/'comparison.md').write_text('\n'.join(out)+'\n',encoding='utf8')
    for row in rows:print(row)
