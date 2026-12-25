import unittest
from unittest.mock import patch,Mock
from types import SimpleNamespace
import numpy as np,torch
from mc_rl.hunt_detection import DetectionHuntingAgent,HuntDetector,select_detection,aim_delta
from mc_rl.hunt_mask import MaskHuntingAgent
class DetectionTests(unittest.TestCase):
 def test_detection_shape(self):
  torch.set_num_threads(1);self.assertEqual(tuple(HuntDetector()(torch.zeros(2,64,64,3,dtype=torch.uint8)).shape),(2,2,16,16))
 def test_item_requires_recent_attack(self):
  item=dict(kind='item',confidence=.95,center=(.5,.5));self.assertIsNone(select_detection([item],False));self.assertEqual(select_detection([item],True),item)
 def test_aim_signs(self):
  yaw,pitch=aim_delta((.7,.3));self.assertGreater(yaw,0);self.assertLess(pitch,0)
 def test_queued_attack_still_updates_vision_without_interrupting(self):
  agent=object.__new__(DetectionHuntingAgent);env=SimpleNamespace(action_repeat=1);agent._env=env;agent.vision_tick=0;agent.phase='food';agent.queue=[{},{}];agent.pending='attack';agent._vision=Mock();agent.current_mask=np.zeros((64,64),np.uint8)
  with patch.object(MaskHuntingAgent,'__call__',return_value={}):agent({},env);agent({},env)
  self.assertEqual(agent._vision.call_count,2);self.assertEqual(len(agent.queue),2)
 def test_lost_target_interrupts_movement_and_refunds_ticks(self):
  agent=object.__new__(DetectionHuntingAgent);env=SimpleNamespace(action_repeat=1);agent._env=env;agent.vision_tick=0;agent.phase='food';agent.queue=[{},{}];agent.pending='forward';agent._vision=Mock();agent.current_mask=np.zeros((64,64),np.uint8);agent.mem=SimpleNamespace(ticks=10);agent.interruptions=0
  with patch.object(MaskHuntingAgent,'__call__',return_value={}):agent({},env)
  self.assertEqual(agent.queue,[]);self.assertEqual(agent.mem.ticks,8);self.assertEqual(agent.interruptions,1)

 def test_metrics_are_json_serializable(self):
  import json,importlib.util
  from pathlib import Path
  spec=importlib.util.spec_from_file_location('detector_training',Path(__file__).resolve().parents[1]/'scripts/train_hunt_detector.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);prob=np.ones((1,2,16,16),np.float32);data=dict(known=np.ones((1,2),bool),centers=[[[[.03125,.03125]],[]]]);result=module.measure(prob,data,0,.5);json.dumps(result);self.assertEqual(result['detections'],1)
