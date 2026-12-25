"""Make reproducible annotation pages for public clean plates and local observations."""
from prepare import OUT, ROOT, H, sheet, np, json, Image


def pages():
    # Hand labels are tied to the original three shards and their exact row order.
    meta = json.loads((OUT/'backgrounds.json').read_text())[:746]
    assert len(meta)==746 and {r['file'].split('-')[1] for r in meta}=={'00000','00010','00001'}
    f = np.load(OUT/'backgrounds.npz')['im']
    rng = np.random.default_rng(631)
    ids=[]
    for biome,limit in [('forest',12),('birch_forest',4),('dark_forest',16),
                        ('old_growth_spruce_taiga',20),('windswept_savanna',12),
                        ('grove',8),('taiga',6),('swamp',2),('sunflower_plains',8),('beach',4),('river',4)]:
        idx=[i for i,m in enumerate(meta) if m['biome']==biome]
        ids.extend(map(int,rng.choice(idx,min(limit,len(idx)),replace=False)))
    extra=[i for i,r in enumerate(meta) if i not in ids and r['biome'] in
           ('old_growth_spruce_taiga','forest','dark_forest','flower_forest','grove','old_growth_birch_forest')]
    ids.extend(extra)
    sheet('tree_pages',[(f[i],meta[i]['biome'][:12]) for i in ids])
    (OUT/'tree_index.json').write_text(json.dumps(ids))
    fixtures=[]
    frames=[]
    def take(path,seed,times):
        with np.load(path/'frames.npz') as a:
            im,ts=a['frames'],a['ticks']
        for t in times:
            j=int(np.argmin(abs(ts-t)))
            image=im[j]
            fixtures.append(dict(source=(path/'frames.npz').relative_to(ROOT).as_posix(),
                                 tick=int(ts[j]),index=j,seed=seed,width=len(image)))
            if len(image)!=128:
                image=np.array(Image.fromarray(image).resize((128,128),Image.Resampling.BILINEAR))
            frames.append(image)
    for name in ['wood_eval_seeds_10','wood_safe_explore_1']:
        c=json.loads((H/'native_128/course_hunt_01/flash_audit.json').read_text())['controls']
        take(ROOT/'diagnostics'/name/'307',307,[r['tick'] for r in c[name+'/307']['alarms']])
    arms=ROOT/'route3/coal/arms01'
    take(arms/'bc/47',47,[1588,1596,1604,1612,1620,1650,1690,1720,1800,1910,2100,2450,3000,3650,4800,5460])
    take(arms/'bc/211',211,[3164,3168,3172,3704,3916,3956])
    take(arms/'dapg/211',211,[3930,4050,4082,5238])
    take(arms/'rules/401',401,[2724,3272,3308,3380,4476,4544,4568,4768,5104,5368])
    for seed in (11,211):
        take(H/f'native_128/course_hunt_01/{seed}',seed,[552 if seed==11 else 608])
    sheet('course_pages',[(a,str(b['seed'])+' '+str(b['tick'])) for a,b in zip(frames,fixtures)])
    (OUT/'course_index.json').write_text(json.dumps(fixtures,indent=1))
    np.save(OUT/'course_frames.npy',np.stack(frames))


if __name__=='__main__':pages()
