from fit_opening18 import checkpoint,HERE,ACTIONS,torch,np,json
torch.set_num_threads(1)
out=HERE/'opening_bc18'
for arm in ('plain','balanced'):
 net=checkpoint(out/arm/'student.pt')
 summary={}
 for s in (78105,78106,78111,78112):
    p=HERE/('teacher18' if s<78107 else 'teacher18b')/str(s)
    with np.load(p/'teacher.npz') as f:
        ticks,y,vec,m=(f[k] for k in ('ticks','labels','vec','mask'))
    a=np.array([net(v,mask) for v,mask in zip(vec,m)])
    b=[]
    for v,mask in zip(vec,m):
        v=v.copy()
        if b:
            v[17:20]=0
            v[17+b[-1]]=1
        b.append(net(v,mask))
    b=np.array(b)
    def switches(x):
        return [(int(ticks[i]),ACTIONS[x[i]]) for i in np.flatnonzero(np.r_[True,x[:-1]!=x[1:]])]
    prev=np.where(m[:,0],0,1)
    for i in range(1,len(prev)):
        if m[i,y[i-1]]:prev[i]=y[i-1]
    row=dict(labels=switches(y),single_errors=ticks[a!=y].tolist(),recursive_errors=int((b!=y).sum()),student=switches(b),repeat_errors=int((prev!=y).sum()))
    print(arm,s,str(row)[:350])
    summary[s]=row
 (out/arm/'replay.json').write_text(json.dumps(summary,indent=2))
