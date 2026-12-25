"""Count coal intersections in archived arrays. No game imports, agent or simulator."""
import gzip
import json
import math
from pathlib import Path
import struct
import numpy as np


ROOT=Path(__file__).resolve().parent
SOLID=[1,2,3,14,15,16,21,24,48,56,73,82,110,129,172]
NEIGHBORS=((0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
SHAPES={
    '直行14':[(i,0) for i in range(1,15)],
    '主巷6加四个侧孔':[(i,0) for i in range(1,7)]+[(i,k) for i in (3,6) for k in (-2,-1,1,2)],
    '十字短巷':[(i,0) for i in range(-3,5) if i]+[(0,i) for i in range(-3,5) if i],
}
assert all(len(set(v))==14 for v in SHAPES.values())


def analyze(path):
    with gzip.open(path,'rb') as f:
        x,z,r=struct.unpack('>iii',f.read(12))
        blocks=np.frombuffer(f.read(),np.uint8).reshape(2*r+1,2*r+1,128)
    assert r>=23
    height=(np.arange(128)*np.isin(blocks,SOLID)).max(axis=2)+1
    candidates=[]
    for dx in range(-8,9):
        for dz in range(-8,9):
            if dx**2+dz**2>64:continue
            i,j=r+dx,r+dz
            y=int(height[i,j])
            col=blocks[i,j]
            if not np.isin(col[y:y+2],[0,31,32,37,38,78,175]).all():continue
            stone=np.flatnonzero(col[:y]==1)
            if len(stone)==0:continue
            first=y-int(stone[-1])
            # A matched set of intact shafts. Exclude coal found in descent
            # across every depth so that only horizontal coverage is measured.
            deepest=max(first+4,10)
            if y<=deepest+1 or not np.isin(col[y-deepest-1:y],SOLID).all():continue
            if (col[y-deepest:y]==16).any():continue
            candidates.append((i,j,y,first))
    if not candidates:return {}
    a,b,y,d=np.array(candidates).T
    result={}
    for depth_name,depth in [('首石+2',d+2),('首石+4',d+4),('地表下10',y*0+10)]:
        for shape,coords in SHAPES.items():
            holes=[]
            for u,v in ((1,0),(0,1),(-1,0),(0,-1)):
                points={(u*p-v*q,v*p+u*q,h) for p,q in coords for h in (0,1)}
                visible={(i+di,j+dj,h+dh) for i,j,h in points for di,dj,dh in NEIGHBORS}
                def values(offsets):
                    i,j,h=np.array(list(offsets)).T
                    return blocks[a[:,None]+i,b[:,None]+j,(y-depth)[:,None]+h]
                direct=values(points)
                holes.append(np.column_stack(((direct==16).any(1),(values(visible)==16).any(1),
                                               np.isin(direct,[0,8,9,10,11,13]).any(1))))
            sample=np.vstack(holes)
            result[depth_name,shape]=[len(sample),*sample.mean(0)]
    return result


def near_vein(sources):
    # Post-hoc sensitivity of the nine already selected historical sites.
    # Keep the sites and stages separate from the generic coverage calculation.
    routes=json.loads((ROOT/'recommended.json').read_text())
    samples={1:[],2:[]}
    for p in sources:
        with gzip.open(p,'rb') as f:
            x,z,r=struct.unpack('>iii',f.read(12))
            data=np.frombuffer(f.read(),np.uint8).reshape(2*r+1,2*r+1,128)
        route,=[a for a in routes if math.dist((x,z),a['home'])<2]
        px,pz,y=route['targets'][0]
        i,j=math.floor(px)-x+r,math.floor(pz)-z+r
        assert data[i,j,y]==16
        for dist,rows in samples.items():
            for dx in range(-dist,dist+1):
                for dz in range(-dist,dist+1):
                    if max(abs(dx),abs(dz))!=dist:continue
                    def touches(offsets):
                        return any((data[i+dx+u,j+dz+v,y:y+2]==16).any() for u,v in offsets)
                    paths=[[(0,0)]+[(k*u,k*v) for k in range(1,5)]
                           for u,v in ((1,0),(-1,0),(0,1),(0,-1))]
                    rows.append([touches([(0,0)]),np.mean([touches(path) for path in paths]),
                                 touches([path[1] for path in paths]+[(0,0)])])
    return samples


def main():
    sources=sorted(ROOT.glob('terrain-*.gz'),key=lambda p:int(p.stem.split('-')[1]))
    maps={p.stem.split('-')[1]:analyze(p) for p in sources}
    assert len(maps)==9 and all(maps.values())
    lines=['# 出生区煤矿的几何覆盖分析','',
           '仅对已经归档的九张地图地形做集合计数。23 号没有对应地形。此分析不启动游戏，也不向智能体提供坐标。下表描述的是煤所在方块和假定巷道之间的空间关系，不能当作实际获煤率。','',
           '每张地图取历史地形中心半径 8 格内有净空的实心起点，要求各比较深度均无竖井空洞、松散方块、液体和已穿过的煤。把第一块石头的深度记作首石。每个候选起点都取四个正方向，在相同深度挖两格高、共 14 个平面位置，均覆盖 28 个方块。不同深度所需的下挖成本未计入。先在每张图内平均，再对九张图等权平均。相邻起点相互重叠，不代表独立对局。','',
           '直行延伸 14 格。主巷前进 6 格，在第 3、6 格左右各挖两格深的孔。十字从起点向四方分别延伸 3、4、3、4 格。直接相交表示路径内有煤。含相邻面还算上墙面、天花板和地板紧邻的煤，只有智能体识别并补挖才可能获得。风险列指路径穿过空气、水、岩浆或砂砾，未估算成本和可通行性。','',
           '| 高度选择 | 形状 | 路径内含煤 | 含相邻面 | 遇空洞、液体或砂砾 |','|---|---|---:|---:|---:|']
    for k in next(iter(maps.values())):
        value=np.mean([v[k][1:] for v in maps.values()],axis=0)
        lines.append('| '+' | '.join([*k,*[f'{n:.1%}' for n in value]])+' |')
    lines+=['','## 首石下两格时的分图结果','','仅统计直接相交，起点数不含朝向。','',
            '| 地图 | 起点数 | 直行 | 四个侧孔 | 十字 |','|---|---:|---:|---:|---:|']
    for seed,v in maps.items():
        n=next(iter(v.values()))[0]//4
        lines.append(f'| {seed} | {n} | '+' | '.join(f"{v['首石+2',shape][1]:.1%}" for shape in SHAPES)+' |')
    lines+=['','## 已经接近已知矿脉时','','[历史点位](README.md)全部按曾经挖到煤的记录挑选。这里固定在已知煤层及其上方一格，分别统计目标格周围 3×3 或 5×5 方框最外圈的偏移落点。比较原地、随机正方向向前四格、四向各一格，两种扩展均多覆盖八个方块。不含返程、井道、转身和真实掉落物拾取。它只说明有地图先验且层高正确时的容错性，不能代表未知区域的成功率。','',
            '| 位置误差 | 偏移落点数 | 原地 | 原地及直行四格 | 原地及四向各一格 |','|---|---:|---:|---:|---:|']
    for dist,rows in near_vein(sources).items():
        lines.append(f'| 第 {dist} 圈 | {len(rows)} | '+' | '.join(f'{n:.1%}' for n in np.mean(rows,axis=0))+' |')
    lines+=['','[历史数据来源和局限](README.md) · [计数脚本](ore_geometry.py)']
    (ROOT/'ORE_GEOMETRY.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines[8:]))


if __name__=='__main__':main()
