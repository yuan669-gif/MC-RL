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

class ItemSpawnOrderTests(unittest.TestCase):
 def test_ground_is_touched_before_item_spawn(self):
  captured=[]
  def capture(spec):
   captured.append(spec.to_xml());return 'validated'
  with patch.object(SurviveDayEnvSpec,'make',capture),patch.object(hunting_arena,'SurviveDayWrapper',side_effect=lambda env,**kwargs:env):
   hunting_arena.make_arena(2202)
  from lxml import etree
  xml=etree.fromstring(captured[0].encode());ns={'m':'http://ProjectMalmo.microsoft.com'}
  drawing=xml.find('.//m:DrawingDecorator',ns)
  self.assertEqual([etree.QName(child).localname for child in drawing],['DrawBlock','DrawItem'])
  ground,item=drawing;self.assertEqual(ground.get('x'),item.get('x'));self.assertEqual(ground.get('z'),item.get('z'))
