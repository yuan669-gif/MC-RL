import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import hunting_arena
from survive_day.survive_specs import SurviveDayEnvSpec
class ArenaTests(unittest.TestCase):
 def test_all_scene_types_pass_real_malmo_schema_without_launching_game(self):
  with patch.object(SurviveDayEnvSpec,'make',return_value='validated') as make, patch.object(hunting_arena,'SurviveDayWrapper',side_effect=lambda env,**kwargs:env):
   for seed in range(2000,2008):
    self.assertEqual(hunting_arena.make_arena(seed),'validated')
   self.assertEqual(make.call_count,8)
 def test_pickup_coordinates_are_integers(self):
  for seed in range(2002,2050,4):
   s=hunting_arena.scene(seed)
   self.assertIsInstance(s['x'],int);self.assertIsInstance(s['z'],int)
