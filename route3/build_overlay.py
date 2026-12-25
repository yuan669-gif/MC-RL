"""Verify the five current TODO answers against the unmodified v1.2.0 files.

The sources in code/mc_rl are authoritative. Never silently replace a
missing answer with one from the archived run.
"""
import ast
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FILES={'ppo':['compute_gae','ppo_loss'],'imitation':['bc_step'],
       'agents':['DaytimeScript.choose'],'expert':['Expert.survival_strategy']}

def find(text,name):
    node=ast.parse(text)
    for part in name.split('.'):
        node,=[f for f in node.body if getattr(f,'name',None)==part]
    return node

def build():
    out=HERE/'code/mc_rl'
    for module,names in FILES.items():
        src=Path('mc_rl')/(module+'.py')
        base=(ROOT/'upstream'/src).read_text(encoding='utf8')
        dest=out/src.name
        team=dest.read_text(encoding='utf8')
        for name in names:
            f,g=find(base,name),find(team,name)
            assert ast.dump(f.args)==ast.dump(g.args),name
            assert isinstance(f.body[-1],ast.Raise)
            pos=1 if ast.get_docstring(g) else 0
            # Skip prefilled statements, e.g. numpy casts above the GAE TODO.
            for stmt in f.body[int(bool(ast.get_docstring(f))):-1]:
                assert ast.dump(stmt)==ast.dump(g.body[pos]),name
                pos+=1
            start=g.body[pos-1].end_lineno if pos else g.lineno
            if len(g.body)<=pos or isinstance(g.body[pos],ast.Raise):
                raise ValueError(f'Unfilled answer: {name}')
            impl=team.splitlines(True)[start:g.end_lineno]
            lines=base.splitlines(True)
            lines[f.body[-1].lineno-1:f.end_lineno]=impl
            base=''.join(lines)
        compile(base,str(src),'exec')
        if team!=base:raise ValueError(f'Changes outside TODO blocks: {dest}')
        print(module,names)
if __name__=='__main__':build()
