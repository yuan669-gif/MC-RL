import sys,unittest,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from eval_dynamic_grounding import GroundingAdapter
from audit_natural_hits import associate_drop
class Scorer:
 def scores(self,x):
  q=torch.zeros(len(x),32,32);q[:,10,20]=.8;return q
class Items:
 def locate(self,image,threshold,device):return [dict(kind='item',center=(.5,.5),confidence=.95)]
class DynamicTests(unittest.TestCase):
 def test_current_heat_coordinates_and_pickup_preserved(self):
  rows=GroundingAdapter(Scorer(),.17,Items()).locate(np.zeros((64,64,3),np.uint8),[.17,.85]);self.assertEqual(rows[0]['center'],(20.5/32,10.5/32));self.assertEqual(rows[1]['kind'],'item')
 def test_unconfirmed_ray_never_associates_animal_damage(self):
  events=[dict(tick=0,ray_target_token=None,associated_health_loss=0.)];associate_drop(events,{1:dict(health=10.)},{1:dict(health=6.)},1);self.assertEqual(events[0]['associated_health_loss'],0.)
 def test_same_identity_damage_counts_and_disappearance_is_not_death(self):
  events=[dict(tick=0,ray_target_token=1,associated_health_loss=0.)];associate_drop(events,{1:dict(health=10.)},{1:dict(health=6.)},1);self.assertEqual(events[0]['associated_health_loss'],4.);self.assertEqual(associate_drop(events,{1:dict(health=6.)},{},2),[])
if __name__=='__main__':unittest.main()
