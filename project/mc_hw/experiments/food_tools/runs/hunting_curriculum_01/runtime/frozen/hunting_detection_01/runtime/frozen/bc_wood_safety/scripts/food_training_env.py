from survive_day.survive_specs import SurviveDayEnvSpec
from survive_day.wrappers import SurviveDayWrapper
from mc_rl.privileged import _build_handlers
from minerl.herobraine.hero import handlers
def make_training_env(seed,meal=False,inventory=None):
 grid,entities,ray=_build_handlers()
 class TrainingSpec(SurviveDayEnvSpec):
  def create_observables(self):
   return super().create_observables()+[grid(),entities(),ray()]
  def create_agent_start(self):
   items=inventory if inventory is not None else [{'type':'wooden_sword','quantity':1}]
   if meal:items.append({'type':'beef','quantity':3})
   start=[handlers.SimpleInventoryAgentStart(items)]
   if meal:start.append(handlers.StartingFoodAgentStart(food=10))
   return start
 return SurviveDayWrapper(TrainingSpec(seed).make(),action_repeat=8,strip_reward=True,max_episode_steps=24000)
