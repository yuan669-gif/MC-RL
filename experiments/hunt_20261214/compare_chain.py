"""Read completed joint07 and joint08 runs, including delayed inventory increments."""
import json
from compare_flex import p,line
def summarize(run,seed):
    r=json.loads((p/run/str(seed)/'result.json').read_text())
    trace=list(map(json.loads,(p/run/str(seed)/'trace.jsonl').read_text().splitlines()))
    t=r['times']
    second=next((x['tick'] for x in trace if x['state']['log']>=2),None)
    a=line(run,seed)
    return a[:4]+[second]+a[4:11]+[r.get('chain',{}).get('recenter_stump',0),r.get('chain',{}).get('extra_pickup_step',0),r['final']['life']]
def report():
    out=['# 同树连续采木对照','',
         '第二木只在宏动作决策帧记录，可能略晚于实际入包。探索截至 1600 刻，三木达标截至 2400 刻，补救阶段截至 3200 刻。回瞄与加步列统计动作次数。两轮地图种子相同，出生位置可能变化。','',
         '|版本|地图|探索|首木|二木观测|三木|四木|合成|等第四木|持剑|拿肉|进食|回瞄|加步|生命|',
         '|'+'---|'*15]
    for seed in (149,211,11,401,23):
        for run in ('joint07','joint08'):
            row=summarize(run,seed)
            out.append('|'+'|'.join(str(v) if v is not None else '—' for v in row)+'|')
    dest=p/'joint08/comparison.md'
    dest.write_text('\n'.join(out)+'\n',encoding='utf8')
    print(dest)
if __name__=='__main__':report()
