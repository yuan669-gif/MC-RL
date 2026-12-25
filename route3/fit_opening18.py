"""Offline opening BC only. No environment, rollout collection or online updates."""
from learn_opening18 import HERE,FEATURES,ACTIONS,fit_bc,load,tensors,Acting,actor
import json,torch,numpy as np,os,hashlib
from pathlib import Path

def checkpoint(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if tuple(ck['features'])!=FEATURES or tuple(ck['actions'])!=ACTIONS:raise ValueError('Incompatible selector')
    net=actor()
    net.load_state_dict(ck['weights'],strict=True)
    return Acting(net)

def main():
    torch.set_num_threads(1)
    folder=HERE/'teacher18'
    cfg=json.loads((folder/'config.json').read_text())
    assert cfg['adapter']==hashlib.sha256((HERE/'student_opening.py').read_bytes()).hexdigest()
    assert set(cfg['seeds']).isdisjoint((11,23,47,83,149,211,307,401,503,607))
    second=HERE/'teacher18b'
    other=json.loads((second/'config.json').read_text())
    assert other['adapter']==cfg['adapter'] and other['revision']==cfg['revision']
    assert set(other['seeds']).isdisjoint((11,23,47,83,149,211,307,401,503,607))
    assert set(cfg['seeds']).isdisjoint(other['seeds'])
    train,test=[load([d/str(s)/'teacher.npz' for d,c in [(folder,cfg),(second,other)]
                      for s in c['seeds'] if (s in c['held_out'])==held]) for held in (False,True)]
    cfg['held_out']+=other['held_out']
    for tag,part in [('train',train),('validation',test)]:
        assert np.array_equal(part['actions'],part['labels'])
        print(tag,sorted(set(part['groups'].tolist())),np.bincount(part['labels'],minlength=3),flush=True)
        if tag=='train' and set(part['labels'])!=set(range(len(ACTIONS))):
            raise ValueError('Collect additional training maps before training')
    out=HERE/'opening_bc18'
    out.mkdir()
    for arm in ('plain','balanced'):
        print('BEGIN',arm,flush=True)
        train_one(train,test,cfg,out/arm,arm)
def train_one(train,test,cfg,out,arm):
    out.mkdir()
    epochs=30
    model,matrix=fit_bc(train,test,epochs,balanced=arm=='balanced')
    path=out/'student.pt'
    torch.save(dict(weights=model.state_dict(),actions=ACTIONS,features=FEATURES,epochs=epochs,seed=0),path)
    infer=checkpoint(path)
    counts=matrix.sum(axis=1)
    data=dict(online_steps=0,online_episodes=0,epochs=epochs,actions=ACTIONS,teacher_revision=cfg['revision'],
              confusion=matrix.tolist(),accuracy=float(matrix.trace()/matrix.sum()),recall=[float(c/n) if n else None for c,n in zip(matrix.diagonal(),counts)],
              majority=float(counts[int(np.argmax(np.bincount(train['labels'])))]/counts.sum()),
              train=int(len(train['labels'])),validation=int(len(test['labels'])),by_map={})
    for s in cfg['held_out']:
        ix=test['groups']==s
        with torch.no_grad():pred=model(tensors(test['vec'][ix],test['mask'][ix]))[0].argmax(1).numpy()
        assert infer(test['vec'][ix][0],test['mask'][ix][0])==pred[0]
        cm=np.zeros_like(matrix)
        np.add.at(cm,(test['labels'][ix],pred),1)
        data['by_map'][str(s)]=dict(n=int(ix.sum()),accuracy=float(np.mean(test['labels'][ix]==pred)),confusion=cm.tolist())
    (out/'offline.json').write_text(json.dumps(data,indent=2))
    print('OFFLINE ONLY',data,flush=True)
if __name__=='__main__':main()
