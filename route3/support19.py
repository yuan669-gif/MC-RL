"""Check whether collected action labels support choosing a different action offline."""
from collections import defaultdict,Counter
from pathlib import Path
import json,numpy as np
from tree_bc18 import Inputs
root=Path(__file__).resolve().parent
groups=defaultdict(Counter)
for folder in ('teacher18','teacher18b'):
    cfg=json.loads((root/folder/'config.json').read_text())
    for seed in cfg['seeds']:
        if seed in cfg['held_out']:continue
        with np.load(root/folder/str(seed)/'teacher.npz') as data:
            ctx=Inputs()
            for v,mask,y in zip(data['vec'],data['mask'],data['labels']):
                x=ctx(v)
                key=tuple(map(int,x[[7,11,17,18,19]]))+(int(mask[0]),)
                groups[key][int(y)]+=1
rows=['# 非课程开局示范覆盖','','每行按五个二值网络输入和扫描是否合法分组。一个动作从未出现过时，不能根据这批示范估计执行它的收益。','','|扫描中|有框|联合时段|有采木历史|有树干线索|可扫描|扫描|采木|探索|','|---|---|---|---|---|---|---:|---:|---:|']
for key,counts in sorted(groups.items()):
    rows.append('|'+'|'.join(map(str,(*key,counts[0],counts[1],counts[2])))+'|')
rows+=['',f'共 {sum(sum(d.values()) for d in groups.values())} 条决策，{len(groups)} 种输入组合，其中 {sum(len(d)>1 for d in groups.values())} 种包含多种执行动作。']
(root/'event19'/'support.md').write_text(chr(10).join(rows),encoding='utf8')
print(rows[-1])
