"""Review arena trials. Record visual hit evidence separately from actual inventory."""
from pathlib import Path
import sys,json
from make_replay import make

def review(root):
    cases=json.loads((root/'config.json').read_text())['cases']
    lines=['# 自制地图追击测试','',
           '每局仅生成一只可自由移动的动物。开局持有木剑，使用标准观测，获得肉或到 600 刻结束。下表为首次事件刻数。命中指局部变红反馈，入包按背包实测。','',
           '|场地|动物与录像|右转|锁定|近距|出击|受击变红|入包|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    summary=[]
    for seed,(kind,layout) in cases.items():
        folder=root/seed
        r=json.loads((folder/'result.json').read_text())
        trace=[json.loads(line) for line in (folder/'trace.jsonl').read_text().splitlines()]
        def first(test):
            return next((v['tick'] for v in trace if test(v)),None)
        line=r['hunt_line']
        row=dict(seed=seed,layout=layout,kind=kind,ticks=r['ticks'],
                 turn=first(lambda v:v['macro']=='exit_right'),
                 lock=next((c[0] for c in line['changes'] if c[1]=='pursue'),None),
                 near=first(lambda v:v['detail'].get('near')),
                 attack=first(lambda v:v['detail']['sent_attack']),
                 flash=next(iter(line['hits']),None),meat=r['times'].get('meat'),
                 swings=sum(v['detail']['sent_attack'] for v in trace),hits=len(line['hits']))
        print(row)
        if not (folder/(seed+'.html')).exists():make(root,int(seed))
        fields=[{'open':'开阔地','corner':'转角'}[layout],f'[{kind}]({seed}/{seed}.html)']
        fields.extend(str(row[key]) if row[key] is not None else '—'
                      for key in ('turn','lock','near','attack','flash','meat'))
        lines.append('|'+ '|'.join(fields)+'|')
        summary.append(row)
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':review(Path(sys.argv[1]))
