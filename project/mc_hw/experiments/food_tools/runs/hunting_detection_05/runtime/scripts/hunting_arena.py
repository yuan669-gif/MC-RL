"""Controlled training/diagnostic scenes only; never used for official evaluation."""
import math
import numpy as np
from survive_day.survive_specs import SurviveDayEnvSpec
from survive_day.wrappers import SurviveDayWrapper
from mc_rl.privileged import _build_handlers
from minerl.herobraine.hero import handlers

def scene(seed,mode=None):
 rng=np.random.default_rng(seed);kind=mode or ('animal','animal','pickup','search')[seed%4]
 distance=float(rng.uniform(2.,4.5));angle=float(rng.uniform(-55,55));x=.5+distance*math.sin(math.radians(angle));z=.5+distance*math.cos(math.radians(angle))
 if kind=='pickup':x=math.floor(x);z=math.floor(z)
 return dict(kind=kind,x=x,z=z,y=64.,yaw=float(rng.uniform(-15,15)),pitch=float(rng.uniform(0,18)),species='Cow' if seed%2 else 'Pig')
def make_arena(seed,mode=None,action_repeat=8):
 s=scene(seed,mode);grid,entities,ray=_build_handlers()
 class Arena(SurviveDayEnvSpec):
  def create_observables(self):return super().create_observables()+[grid(),entities(),ray()]
  def create_agent_start(self):
   return [handlers.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)]),handlers.AgentStartPlacement(x=.5,y=64,z=.5,yaw=s['yaw'],pitch=s['pitch'])]
  def create_server_world_generators(self):return [handlers.FlatWorldGenerator(force_reset=True,generatorString='3;7,62*3,2;1;')]
  def create_server_initial_conditions(self):
   return [handlers.TimeInitialCondition(allow_passage_of_time=True,start_time=0),handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(allow_spawning=False)]
  def create_server_decorators(self):
   if s['kind']=='animal':draw='<DrawEntity x="{x}" y="64" z="{z}" type="{species}"/>'.format(**s)
   elif s['kind']=='pickup':
    # DrawItem does not force-load its chunk (unlike DrawEntity).
    # Touch the existing ground first so off-origin item spawns can succeed.
    draw=('<DrawBlock x="{x:d}" y="63" z="{z:d}" type="grass"/>'
          '<DrawItem x="{x:d}" y="64" z="{z:d}" type="beef"/>').format(**s)
   else:draw=''
   return [handlers.DrawingDecorator(draw)] if draw else []
 spec=Arena(seed)
 # Fail locally on malformed mission XML instead of waiting for a socket timeout.
 from lxml import etree
 import minerl
 from pathlib import Path
 schema=etree.XMLSchema(etree.parse(str(Path(minerl.__file__).parent/'Malmo/Schemas/Mission.xsd')))
 schema.assertValid(etree.fromstring(spec.to_xml().encode()))
 return SurviveDayWrapper(spec.make(),action_repeat=action_repeat,strip_reward=True,max_episode_steps=24000)
