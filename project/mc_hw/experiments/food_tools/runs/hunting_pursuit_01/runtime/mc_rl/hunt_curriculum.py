"""RGB-only grounding and short-horizon imitation. No privileged policy inputs."""
import numpy as np
import torch
from torch import nn

ACTIONS=('idle','left','right','up','down','forward','jump_forward','attack')

class CurriculumNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,24,3,2,1),nn.ReLU(),nn.Conv2d(24,48,3,2,1),nn.ReLU(),nn.Conv2d(48,64,3,padding=2,dilation=2),nn.ReLU(),nn.Conv2d(64,64,3,padding=4,dilation=4),nn.ReLU())
        self.heat=nn.Conv2d(64,1,1)
        self.memory=nn.GRU(130,96,batch_first=True)
        self.actions=nn.Linear(96,len(ACTIONS))
    def forward(self,images,scalars,hidden=None):
        b,t,h,w,c=images.shape
        feat=self.encoder(images.reshape(b*t,h,w,c).permute(0,3,1,2).float()/255.)
        heat=self.heat(feat)
        attention=heat.flatten(2).softmax(-1)
        local=(feat.flatten(2)*attention).sum(-1)
        x=torch.cat((feat.mean((2,3)),local,scalars.reshape(b*t,2)),1).reshape(b,t,130)
        y,hidden=self.memory(x,hidden)
        return heat.reshape(b,t,16,16),self.actions(y),hidden

def scalar_state(state,previous):
    return np.array([state['pitch']/90.,previous/(len(ACTIONS)-1)],np.float32)

def low_action(env,index,state,tick,last_attack):
    action=env.action_space.no_op()
    name=ACTIONS[int(index)]
    if state['hand']!='wooden_sword' and state['wooden_sword']:
        action['equip']='wooden_sword';return action
    if name in ('left','right'):action['camera']=np.array([0.,-4. if name=='left' else 4.],np.float32)
    if name in ('up','down'):
        delta=-3. if name=='up' else 3.
        action['camera']=np.array([np.clip(delta,-state['pitch'],65.-state['pitch']),0.],np.float32)
    if name in ('forward','jump_forward'):action['forward']=1;action['jump']=int(name=='jump_forward')
    if name=='attack' and tick-last_attack>=14:action['attack']=1
    return action
