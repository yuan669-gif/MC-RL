import json
from pathlib import Path
import hunting_arena
from mc_rl.task_env import TaskEnv
from mc_rl.training_runtime import reset_with_retry
from mc_rl.macros import MACRO_INDEX
out=Path(__file__).resolve().parents[2]/'pickup_probe.json'
original=hunting_arena._build_handlers
raw=[]
def capture_handlers():
 grid,entities,ray=original()
 class Capture(entities):
  def from_hero(self,info):
   raw.append(dict(entities=info.get('priv_entities'),x=info.get('xpos',info.get('XPos')),y=info.get('ypos',info.get('YPos'))))
   return super().from_hero(info)
 return grid,Capture,ray
hunting_arena._build_handlers=capture_handlers
env=TaskEnv(lambda seed:hunting_arena.make_arena(seed))
rows=[]
try:
 obs=reset_with_retry(env,'hunt',2202)
 for step in range(8):
  rows.append(dict(step=step,ticks=env.mem.ticks,raw=raw[-1],decoded=(env.priv or {}).get('entities'),meat=env.state['meat']))
  print('PICKUP_PROBE',rows[-1],flush=True)
  obs,_,done,_=env.step(MACRO_INDEX['noop'])
  if done:break
finally:
 env.close();out.write_text(json.dumps(rows,indent=2))
