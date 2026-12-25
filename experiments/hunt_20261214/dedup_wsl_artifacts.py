"""Only replace byte-identical old replay/cache copies with links to D:."""
from pathlib import Path
import hashlib,os,json,sys,shutil
src=Path('/home/nxz/mc_hw')
dst=Path('/mnt/d/2027-1/AI/Assignment2/project/mc_hw')
log=Path(__file__).with_name('dedup_wsl_manifest.jsonl')
runs=src/'experiments/food_tools/runs'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1048576),b''):h.update(buf)
    return h.hexdigest()
def weights():
    return {str(p):sha(p) for p in src.rglob('*') if p.suffix in ('.pt','.pth','.ckpt') and p.is_file()}
if __name__=='__main__':
    assert src.resolve()==src and dst.resolve()==dst and os.path.ismount('/mnt/d')
    assert not any(p.read_text().strip().startswith(('java','Xvfb')) or (p.read_text().strip().startswith('python') and int(p.parent.name)!=os.getpid()) for p in Path('/proc').glob('[0-9]*/comm') if p.exists())
    before=weights()
    candidates=[src/'minerl-0.4.4-cp38-cp38-linux_x86_64.whl']
    candidates+=list(runs.glob('*/training/patches.npz'))
    for ext in ['npz','html']:
        candidates.extend(runs.glob('*/*/replays/*.'+ext))
    count=size=skipped=0
    with log.open('a',buffering=1) as f:
        for p in candidates:
            q=dst/p.relative_to(src)
            if not p.is_file() or p.resolve()!=p or not q.is_file() or q.resolve()!=q or p.stat().st_size!=q.stat().st_size:
                skipped+=1
                continue
            h=sha(p)
            if sha(q)!=h:
                skipped+=1
                continue
            st=p.stat()
            tmp=p.with_name(p.name+'.link-to-D')
            tmp.symlink_to(q)
            assert tmp.samefile(q) and st.st_mtime_ns==p.stat().st_mtime_ns and st.st_ino==p.stat().st_ino
            tmp.replace(p)
            assert p.is_symlink() and p.samefile(q)
            print(json.dumps(dict(original=str(p),target=str(q),sha256=h,bytes=st.st_size)),file=f)
            count+=1
            size+=st.st_size
    assert weights()==before
    print('linked',count,'bytes',size,'skipped',skipped,'weights unchanged',len(before))
