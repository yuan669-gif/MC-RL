"""Training/diagnostic arena with identity labels excluded from student observations."""
import math
import numpy as np
from minerl.herobraine.hero import handlers,spaces
from minerl.herobraine.hero.handlers.translation import TranslationHandler
from survive_day.survive_specs import SurviveDayEnvSpec
from survive_day.wrappers import SurviveDayWrapper
from mc_rl.privileged import _build_handlers
from hunting_arena import scene

def make_reference_arena(seed,repeat=8):
 s=scene(seed,mode='animal');grid,entities,ray=_build_handlers()
 class Identities(TranslationHandler):
  def __init__(self):super().__init__(spaces.Box(low=-100000,high=100000,shape=(24,8),dtype=np.float32));self.tokens={}
  def to_string(self):return 'priv_goal_entities'
  def xml_template(self):return ''
  def from_universal(self,x):return self.space.no_op()
  def from_hero(self,info):
   out=np.zeros((24,8),np.float32);px=info.get('xpos',info.get('XPos'));py=info.get('ypos',info.get('YPos'));pz=info.get('zpos',info.get('ZPos'));sight=info.get('LineOfSight') or {};n=0
   if px is None:return out
   for e in info.get('priv_entities') or []:
    if e.get('name') not in ('Cow','Pig') or not e.get('id'):continue
    key=e['id'];token=self.tokens.setdefault(key,len(self.tokens)+1)
    hit=sight.get('hitType')=='entity' and sight.get('distance',100)<=3 and sum((float(sight.get(k,1e6))-e[k])**2 for k in ('x','y','z'))<.01
    out[n]=(token,1 if e['name']=='Cow' else 2,e['x']-px,e['y']-py,e['z']-pz,e.get('life',20.),float(hit),1.);n+=1
    if n>=24:break
   return out
 class Arena(SurviveDayEnvSpec):
  def create_observables(self):return super().create_observables()+[grid(),entities(),ray(),Identities()]
  def create_agent_start(self):return [handlers.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)]),handlers.AgentStartPlacement(x=.5,y=64,z=.5,yaw=s['yaw'],pitch=s['pitch'])]
  def create_server_world_generators(self):return [handlers.FlatWorldGenerator(force_reset=True,generatorString='3;7,62*3,2;1;')]
  def create_server_initial_conditions(self):return [handlers.TimeInitialCondition(allow_passage_of_time=True,start_time=0),handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(allow_spawning=False)]
  def create_server_decorators(self):
   distractor=s['species'] if seed%3==0 else ('Pig' if s['species']=='Cow' else 'Cow')
   return [handlers.DrawingDecorator('<DrawEntity x="{x}" y="64" z="{z}" type="{species}"/><DrawEntity x="-3.5" y="64" z="5.5" type="{other}"/>'.format(**s,other=distractor))]
 spec=Arena(seed)
 from lxml import etree
 import minerl
 from pathlib import Path
 schema=etree.XMLSchema(etree.parse(str(Path(minerl.__file__).parent/'Malmo/Schemas/Mission.xsd')));schema.assertValid(etree.fromstring(spec.to_xml().encode()))
 return SurviveDayWrapper(spec.make(),action_repeat=repeat,strip_reward=True,max_episode_steps=24000)

def identity_rows(raw):return [r for r in np.asarray(raw.get('priv_goal_entities',np.zeros((0,8)))).reshape(-1,8) if r[7]>.5]
