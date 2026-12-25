"""Training-only physical animals in naturally generated terrain; no flat-world generator."""
import argparse,json,math
from pathlib import Path
import numpy as np
from mc_rl.privileged import _build_handlers,extract,grid_index,GRID_MIN,GRID_MAX
from mc_rl.features import snapshot,pov_array
from mc_rl.hunt_spatial import projection
from mc_rl.expert import target_angles

def cell(priv,x,y,z):
 if any(v<lo or v>hi for v,lo,hi in zip((x,y,z),GRID_MIN,GRID_MAX)):return 0
 return int(priv['grid'][grid_index(x,y,z)])

def clear_line(priv,entity,height=None):
 target=np.array([entity['dx'],entity['dy']+(height if height is not None else (.65 if entity['name']=='Cow' else .4)),entity['dz']]);start=np.array([0.,1.62,0.]);offset=np.asarray(priv['grid_offset']);length=float(np.linalg.norm(target-start))
 for f in np.linspace(0,1,max(2,int(length/.2))):
  point=start+(target-start)*f;xyz=np.floor(point-offset).astype(int)
  if cell(priv,*map(int,xyz))!=1:return False
 return True

def labels(state,priv):
 # A blocked center is not evidence that the entire animal is invisible.
 points=np.zeros((2,8,2),np.float32);valid=np.zeros((2,8),bool);pixel_known=np.zeros((2,16,16),bool);pixel_known[0]=True;centers=[];uncertain=[]
 for e in priv.get('entities',[]):
  if e['name'] not in ('Cow','Pig'):continue
  q=projection(e,state)
  if q is None:continue
  x,y,d=q
  if not (-.15<x<1.15 and -.15<y<1.15):continue
  heights=(.35,.65,1.05,1.3) if e['name']=='Cow' else (.2,.4,.65,.8)
  visible=[]
  for height in heights:
   # projection adds the species-specific body-center height internally.
   point=projection(dict(e,dy=e['dy']+height-(.65 if e['name']=='Cow' else .4)),state)
   if point is not None and .03<point[0]<.97 and .03<point[1]<.97 and d<=9 and clear_line(priv,e,height):visible.append(point[:2])
  radius=max(.06,min(.3,.45/max(d,1.)))
  if visible:centers.append(np.mean(visible,axis=0).tolist())
  else:
   x0=max(0,int((x-radius)*16));x1=min(16,int(np.ceil((x+radius)*16)));y0=max(0,int((y-radius*1.8)*16));y1=min(16,int(np.ceil((y+radius*1.8)*16)));pixel_known[0,y0:y1,x0:x1]=False;uncertain.append([x,y])
 for i,c in enumerate(centers[:8]):
  points[0,i]=c;valid[0,i]=True;x,y=[int(v*16) for v in c];pixel_known[0,max(0,y-1):min(16,y+2),max(0,x-1):min(16,x+2)]=True
 return points,valid,np.array([bool(pixel_known[0].any()),False]),pixel_known

def choose_ground(state,priv,min_d=3,max_d=7):
 candidates=[]
 for x in range(-7,8):
  for z in range(-7,8):
   d=math.hypot(x,z)
   if not min_d<=d<=max_d:continue
   for y in range(-3,1):
    if cell(priv,x,y,z) in (2,4,5,9,10) and cell(priv,x,y+1,z)==1 and cell(priv,x,y+2,z)==1:
     candidates.append((abs(y+1)+.03*d,dict(x=math.floor(state['x'])+x+.5,y=math.floor(state['y'])+y+1,z=math.floor(state['z'])+z+.5)))
 return min(candidates,key=lambda q:q[0])[1] if candidates else None

def make_scene(seed,cfg):
 from survive_day.survive_specs import SurviveDayEnvSpec
 from survive_day.wrappers import SurviveDayWrapper
 from minerl.herobraine.hero import handlers
 grid,entities,ray=_build_handlers()
 class Scene(SurviveDayEnvSpec):
  def create_observables(self):return super().create_observables()+[grid(),entities(),ray()]
  def create_agent_start(self):
   out=[handlers.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)])]
   if cfg.get('placement'):out.append(handlers.AgentStartPlacement(**cfg['placement']))
   return out
  def create_server_initial_conditions(self):return [handlers.TimeInitialCondition(allow_passage_of_time=True,start_time=0),handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(allow_spawning=True)]
  def create_server_decorators(self):
   target=cfg.get('target')
   if target is None:return []
   xml='<DrawEntity x="{x}" y="{y}" z="{z}" type="{species}"/>'.format(**target)
   table=cfg.get('table')
   if table:xml+='<DrawBlock x="{x}" y="{y}" z="{z}" type="crafting_table"/>'.format(**{k:int(v) for k,v in table.items()})
   return [handlers.DrawingDecorator(xml)]
 return SurviveDayWrapper(Scene(seed).make(),action_repeat=2,strip_reward=True,max_episode_steps=24000)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--start',type=int,required=True);ap.add_argument('--count',type=int,required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);report=json.loads((out/'diagnostics.json').read_text()) if (out/'diagnostics.json').exists() else []
 for seed in range(a.start,a.start+a.count):
  if (out/f'natural_{seed}.npz').exists():continue
  cfg={};env=make_scene(seed,cfg)
  try:
   obs=env.reset();state=snapshot(obs);priv=extract(obs);target=choose_ground(state,priv)
   if target is None:print('NATURAL_LABEL_SKIP_NO_GROUND',seed,flush=True);continue
   cfg['placement']=dict(x=state['x'],y=state['y'],z=state['z'],yaw=0.,pitch=0.);cfg['target']=dict(target,species='Cow' if seed%2==0 else 'Pig');cfg['table']=choose_ground(state,priv,1.5,3);obs=env.reset();images=[];points=[];valids=[];knowns=[];pixel_masks=[];raw_entities=[];poses=[];grids=[];offsets=[];previews=set()
   for step in range(280):
    state=snapshot(obs);priv=extract(obs);center,valid,known,pixel_mask=labels(state,priv);image=pov_array(obs);images.append(image);points.append(center);valids.append(valid);knowns.append(known);pixel_masks.append(pixel_mask);raw_entities.append(np.asarray(obs['priv_entities']).copy());poses.append([state[k] for k in ('x','y','z','yaw','pitch')]);grids.append(priv['grid'].copy());offsets.append(priv['grid_offset'])
    category='positive' if known[0] and valid[0].any() else 'negative' if known[0] else 'ambiguous'
    if category not in previews and category!='ambiguous':
     from PIL import Image,ImageDraw
     view=Image.fromarray(image).resize((256,256));draw=ImageDraw.Draw(view)
     for x,y in center[0,valid[0]]:draw.ellipse((x*256-4,y*256-4,x*256+4,y*256+4),outline='cyan',width=2)
     view.save(out/f'preview_{seed}_{category}.png');previews.add(category)
    animals=[e for e in priv.get('entities',[]) if e['name'] in ('Cow','Pig')]
    action=env.action_space.no_op()
    if step%80<52 and animals:
     e=min(animals,key=lambda e:math.hypot(e['dx'],e['dz']));yaw,pitch,d=target_angles(e['dx'],e['dy']+(.65 if e['name']=='Cow' else .4),e['dz']);dy=(yaw-state['yaw']+180)%360-180;dp=float(np.clip(pitch,0,45))-state['pitch'];action['camera']=np.array([np.clip(dp,-5,5)/2,np.clip(dy,-10,10)/2],np.float32)
     if abs(dy)<10 and d>3:action['forward']=1;action['jump']=int(step%10==0)
    else:
     target_pitch=[0,20,40,-20][(step//20)%4];action['camera']=np.array([np.clip(target_pitch-state['pitch'],-8,8)/2,15/2],np.float32)
    obs,_,done,_=env.step(action)
    if done:break
   data=dict(pov=np.stack(images),centers=np.stack(points),center_valid=np.stack(valids),known=np.stack(knowns),pixel_known=np.stack(pixel_masks),label_schema=np.asarray(2),entities=np.stack(raw_entities),pose=np.asarray(poses),grid=np.stack(grids),grid_offset=np.asarray(offsets));np.savez_compressed(out/f'natural_{seed}.npz',**data);row=dict(seed=seed,frames=len(images),positive=int(np.sum(data['known'][:,0]&data['center_valid'][:,0].any(-1))),negative=int(np.sum(data['known'][:,0]&~data['center_valid'][:,0].any(-1))),physical_training_animal=True,natural_terrain=True);report=[x for x in report if x['seed']!=seed]+[row];(out/'diagnostics.json').write_text(json.dumps(report,indent=2));print('NATURAL_LABEL_DONE',row,flush=True)
  finally:env.close()
if __name__=='__main__':main()
